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
"""NemotronH's split residual stream (adapter/sequence_parallel.py).

`forward` on CPU with TP simulated: every rank holds an equal share of each
partial (the toy embedding and mixers divide by the TP size), so a norm's
reduce-scatter is this rank's rows of TP x the partial and its all-gather
rebuilds the rows from the one rank's values, which every rank computes alike
here. It must then match vLLM's NemotronHModel.forward exactly. `_norm_body`
runs for real on an 8-device mesh.
"""

import itertools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.model_executor.models import nemotron_h
from vllm.model_executor.models.interfaces import EagleModelMixin

from vllm_torchtpu.distributed import tpu_communicator
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
    sequence_parallel,
)

TP, HIDDEN, VOCAB = 8, 64, 97
# A vocab that splits evenly over the TP ranks, as the checkpoint's does.
VOCAB_SHARDED = 128
_RANK = 5


class _Norm(torch.nn.Module):
    """vLLM's RMSNorm contract: norm(x) or (norm(x + residual), x + residual)."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.rand(HIDDEN, generator=torch.Generator().manual_seed(seed)) + 0.5
        )

    def forward(self, x, residual=None):
        h = x if residual is None else x + residual
        out = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight
        return out if residual is None else (out, h)


class _Mixer(torch.nn.Module):
    """A row-wise mixer whose TP partial is 1/TP of its output (no all-reduce:
    the split forward sums partials itself)."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter(torch.randn(HIDDEN, HIDDEN, generator=g) / 8)

    def forward(self, hidden_states, **kwargs):
        return torch.tanh(hidden_states @ self.w) / TP


class _Layer(torch.nn.Module):
    forward = nemotron_h.NemotronHMambaDecoderLayer.forward

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.norm, self.mixer = _Norm(seed), _Mixer(seed + 100)


class _Model(torch.nn.Module, EagleModelMixin):
    def __init__(self, layers: int = 4) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.embed = torch.nn.Parameter(torch.randn(VOCAB, HIDDEN, generator=g))
        # The whole table `arm` gathers from the ranks' shards.
        self.embed_tokens = torch.nn.Module()
        self.embed_tokens.register_buffer(
            sequence_parallel.TABLE_ATTR, self.embed.detach(), persistent=False
        )
        self.layers = torch.nn.ModuleList(_Layer(i) for i in range(layers))
        self.start_layer, self.end_layer = 0, layers
        self.norm_f = _Norm(99)

    def embed_input_ids(self, input_ids):
        return self.embed[input_ids] / TP


def _flags(all_gather_offload_bytes: int = 2 * HIDDEN * 1024, **drop) -> str:
    flags = {
        **sequence_parallel.SPARSE_CORE_FLAGS,
        sequence_parallel.ALL_GATHER_OFFLOAD_FLAG: str(all_gather_offload_bytes),
    }
    return " ".join(f"{k}={v}" for k, v in flags.items() if k not in drop.values())


def _vllm_config(
    pp: int = 1, prompt_embeds: bool = False, spec=None, dtype=torch.bfloat16
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
        model_config=SimpleNamespace(enable_prompt_embeds=prompt_embeds, dtype=dtype),
        speculative_config=spec,
    )


def _armable_model(monkeypatch):
    """A model whose backbone `arm` accepts: no norms to build ops for, and
    an embedding whose table is already gathered (`_embed` stands in for the
    embedding op)."""
    monkeypatch.setattr(sequence_parallel, "_norms", lambda backbone: [])
    monkeypatch.setattr(sequence_parallel, "_get_embed_op", lambda *a: "embed_op")
    embed_tokens = SimpleNamespace(**{sequence_parallel.TABLE_ATTR: object()})
    first = SimpleNamespace(norm=SimpleNamespace(variance_epsilon=1e-5))
    return SimpleNamespace(
        model=SimpleNamespace(
            config=SimpleNamespace(hidden_size=HIDDEN),
            layers=[first],
            start_layer=0,
            embed_tokens=embed_tokens,
        )
    )


def _arm(monkeypatch, libtpu_args: str):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", libtpu_args)
    monkeypatch.setattr(sequence_parallel.ir_ops, "tpu_rms_norm_selected", lambda: True)
    model = _armable_model(monkeypatch)
    sequence_parallel.arm(object(), model, _vllm_config(), "mesh", TP, True)


@pytest.fixture
def armed(monkeypatch):
    impl = object()
    monkeypatch.setattr(tpu_communicator, "installed_model_all_reduce", lambda: impl)
    pp = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(sequence_parallel, "get_pp_group", lambda: pp)
    monkeypatch.setattr(nemotron_h, "get_pp_group", lambda: pp)
    monkeypatch.setenv("LIBTPU_INIT_ARGS", _flags())
    monkeypatch.setattr(sequence_parallel.ir_ops, "tpu_rms_norm_selected", lambda: True)
    model = _armable_model(monkeypatch)
    sequence_parallel.arm(impl, model, _vllm_config(), "mesh", TP, True)
    yield impl
    sequence_parallel.disarm()


def _simulate_tp(monkeypatch, gathered: list):
    def norm(module, partial, residual):
        rows = (partial * TP).chunk(TP)[_RANK]
        if residual is None:
            out, new = module(rows), rows
        else:
            out, new = module(rows, residual.reshape(rows.shape))
        gathered.append(out)
        return torch.cat([out] * TP), new.reshape(partial.shape[0], -1)

    def embed(ids, table, weight):
        rows = table[ids].chunk(TP)[_RANK]
        out = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-5) * weight
        gathered.append(out)
        return torch.cat([out] * TP), rows.reshape(ids.shape[0], -1)

    monkeypatch.setattr(sequence_parallel, "norm", norm)
    armed = sequence_parallel._ARMED
    monkeypatch.setattr(sequence_parallel, "_ARMED", armed._replace(embed_op=embed))


def test_buckets_split_from_128_rows_per_rank(armed):
    assert [sequence_parallel.shards_rows(t) for t in (16, 32, 1016, 1024, 8192)] == [
        False,
        False,
        False,
        True,
        True,
    ]


def test_unarmed_nothing_splits():
    assert not sequence_parallel.shards_rows(8192)


@pytest.mark.parametrize(
    "dropped",
    [*sequence_parallel.SPARSE_CORE_FLAGS, sequence_parallel.ALL_GATHER_OFFLOAD_FLAG],
)
def test_without_both_sparse_cores_it_stays_off(monkeypatch, dropped):
    """With the libtpu defaults for any of these flags the reduce-scatter and
    all-gather cost more than the all-reduce they replace."""
    _arm(monkeypatch, _flags(flag=dropped))

    assert not sequence_parallel.shards_rows(8192)
    sequence_parallel.disarm()


@pytest.mark.parametrize(
    ("config", "moe_layers_partial", "tpu_norm"),
    [
        (_vllm_config(pp=2), True, True),
        (_vllm_config(dtype=torch.float32), True, True),
        (_vllm_config(prompt_embeds=True), True, True),
        (_vllm_config(spec=object()), True, True),
        (
            SimpleNamespace(**vars(_vllm_config()), weight_transfer_config=object()),
            True,
            True,
        ),
        (_vllm_config(), False, True),
        (_vllm_config(), True, False),
    ],
)
def test_what_the_split_forward_does_not_carry_keeps_it_off(
    monkeypatch, config, moe_layers_partial, tpu_norm
):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", _flags())
    monkeypatch.setattr(
        sequence_parallel.ir_ops, "tpu_rms_norm_selected", lambda: tpu_norm
    )
    monkeypatch.setattr(sequence_parallel, "_norms", lambda backbone: [])
    model = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(hidden_size=HIDDEN))
    )

    sequence_parallel.arm(object(), model, config, "mesh", TP, moe_layers_partial)

    assert not sequence_parallel.shards_rows(8192)


def test_only_buckets_whose_all_gather_the_sparse_cores_run_split(monkeypatch):
    _arm(monkeypatch, _flags(all_gather_offload_bytes=2 * HIDDEN * 2048))

    assert [sequence_parallel.shards_rows(t) for t in (1024, 2048, 8192)] == [
        False,
        True,
        True,
    ]
    sequence_parallel.disarm()


def test_split_forward_matches_vllm_forward(monkeypatch, armed):
    """Each rank holds its rows of the stock stream: its rows of the
    embedding looked up in the whole table, layer norms on 1/TP of the rows,
    the mixers on all of them, the final norm gathered."""
    gathered = []
    _simulate_tp(monkeypatch, gathered)
    model = _Model()
    rows = 1024 // TP
    # Every rank's rows hold the same tokens, as the simulated gather assumes.
    ids = torch.randint(0, VOCAB, (rows,), generator=torch.Generator().manual_seed(3))
    ids = ids.repeat(TP)

    split = sequence_parallel.forward(model, ids)

    # vLLM's forward on the summed stream: a TP partial times TP.
    stock = model.__class__
    model.embed_input_ids = lambda i: stock.embed_input_ids(model, i) * TP
    for layer in model.layers:
        layer.mixer.forward = lambda x, m=layer.mixer, **kw: _Mixer.forward(m, x) * TP
    vllm_forward = (
        sequence_parallel._ORIGINAL_FORWARD or nemotron_h.NemotronHModel.forward
    )
    want = vllm_forward(model, ids, torch.arange(ids.shape[0]))

    torch.testing.assert_close(split, want, rtol=1e-6, atol=1e-6)
    # One gather of `rows` rows per layer and one of the final norm.
    assert [g.shape[0] for g in gathered] == [rows] * (len(model.layers) + 1)


def test_patched_forward_routes_by_bucket_without_a_closure(monkeypatch, armed):
    """The installed forward has no closure, which `lean_forward.lean_function`
    refuses (the served host loop then rebuilds ~900 graph inputs per step
    through Dynamo's code), and sends only split buckets to `forward`."""
    stock = sequence_parallel._ORIGINAL_FORWARD or nemotron_h.NemotronHModel.forward
    monkeypatch.setattr(sequence_parallel, "_ORIGINAL_FORWARD", None)
    monkeypatch.setattr(nemotron_h.NemotronHModel, "forward", stock)
    calls = []
    original = nemotron_h.NemotronHModel.forward
    sequence_parallel.patch_model_forward()
    patched = nemotron_h.NemotronHModel.forward
    assert patched is not original
    assert patched.__closure__ is None and not patched.__code__.co_freevars

    monkeypatch.setattr(
        sequence_parallel, "_ORIGINAL_FORWARD", lambda *a: calls.append("stock")
    )
    monkeypatch.setattr(sequence_parallel, "forward", lambda *a: calls.append("split"))
    for tokens in (16, 1024):
        patched(None, torch.zeros(tokens, dtype=torch.long), None)
    assert calls == ["stock", "split"]


def test_split_forward_refuses_without_the_installed_all_reduce(monkeypatch, armed):
    monkeypatch.setattr(tpu_communicator, "installed_model_all_reduce", lambda: None)

    with pytest.raises(RuntimeError, match="not installed"):
        sequence_parallel.forward(_Model(), torch.zeros(1024, dtype=torch.long))


@pytest.mark.parametrize(
    ("first", "last", "embeds", "aux"),
    [
        (c[0], c[1], c[2], c[3])
        for c in itertools.product([True, False], repeat=4)
        if not (c[0] and c[1] and not c[2] and not c[3])
    ],
)
def test_split_forward_refuses_what_it_does_not_carry(
    monkeypatch, armed, first, last, embeds, aux
):
    pp = SimpleNamespace(is_first_rank=first, is_last_rank=last)
    monkeypatch.setattr(sequence_parallel, "get_pp_group", lambda: pp)
    model = _Model()
    if aux:
        model.aux_hidden_state_layers = (1,)
    ids = torch.zeros(1024, dtype=torch.long)
    embeds_arg = torch.zeros(1024, HIDDEN) if embeds else None

    with pytest.raises(NotImplementedError):
        sequence_parallel.forward(model, ids, embeds_arg)


@pytest.mark.parametrize("with_residual", [False, True])
def test_norm_body_normalizes_each_ranks_rows_of_the_sum(with_residual):
    """The real collectives on an 8-device mesh: mesh index i ends with the
    normed rows of every rank and its own rows [i * T / n, (i + 1) * T / n)
    of the sum (plus the residual), against a float64 reference of the
    `tpu` providers' arithmetic."""
    if len(jax.devices()) < TP:
        pytest.skip(f"needs {TP} devices, has {len(jax.devices())}")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:TP]), ("ep",))
    rows, eps = 16, 1e-5
    tokens = rows * TP
    rng = np.random.default_rng(0)
    partials = rng.standard_normal((TP, tokens, HIDDEN)).astype(jnp.bfloat16)
    residual = rng.standard_normal((tokens, HIDDEN)).astype(jnp.bfloat16)
    weight = (rng.random(HIDDEN) + 0.5).astype(np.float32)
    spec = jax.sharding.PartitionSpec("ep")
    in_specs = (spec, spec, jax.sharding.PartitionSpec())
    args = (
        jnp.asarray(partials.reshape(TP * tokens, HIDDEN)),
        jnp.asarray(residual.reshape(tokens, HIDDEN).reshape(TP * tokens, -1)),
        jnp.asarray(weight),
    )
    if not with_residual:
        in_specs, args = (in_specs[0], in_specs[2]), (args[0], args[2])
    body = jax.shard_map(
        lambda *a: sequence_parallel._norm_body(*a, axis="ep", eps=eps),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=(spec, spec),
        check_vma=False,
    )
    gathered, new_residual = jax.jit(body)(*args)

    summed = partials.astype(np.float32).sum(0).astype(jnp.bfloat16)
    want_rows = summed.astype(np.float64)
    if with_residual:
        want_rows = (want_rows + residual.astype(np.float64)).astype(jnp.bfloat16)
    want_rows = np.asarray(want_rows, np.float64)
    var = (want_rows**2).mean(-1, keepdims=True)
    want = want_rows / np.sqrt(var + eps) * weight
    got = np.asarray(gathered.astype(jnp.float32)).reshape(TP, tokens, HIDDEN)
    for i in range(TP):  # every rank holds every rank's normed rows
        np.testing.assert_allclose(got[i], want, rtol=2e-2, atol=2e-2)
    got_rows = np.asarray(new_residual.astype(jnp.float32)).reshape(tokens, HIDDEN)
    np.testing.assert_allclose(got_rows, want_rows, rtol=3e-2, atol=0.1)


def test_embed_body_looks_up_and_normalizes_each_ranks_rows():
    """The real collective on an 8-device mesh: mesh index i looks up its own
    tokens [i * T / n, (i + 1) * T / n) in the whole table, and every rank
    ends with every rank's normed rows; the lookup is exact."""
    if len(jax.devices()) < TP:
        pytest.skip(f"needs {TP} devices, has {len(jax.devices())}")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:TP]), ("ep",))
    rows, eps = 16, 1e-5
    tokens = rows * TP
    rng = np.random.default_rng(0)
    table = rng.standard_normal((VOCAB, HIDDEN)).astype(jnp.bfloat16)
    ids = rng.integers(0, VOCAB, tokens).astype(np.int32)
    weight = (rng.random(HIDDEN) + 0.5).astype(np.float32)
    spec, rep = jax.sharding.PartitionSpec("ep"), jax.sharding.PartitionSpec()
    body = jax.shard_map(
        lambda *a: sequence_parallel._embed_body(*a, axis="ep", eps=eps, n=TP),
        mesh=mesh,
        in_specs=(rep, rep, rep),
        out_specs=(spec, spec),
        check_vma=False,
    )
    gathered, residual = jax.jit(body)(
        jnp.asarray(ids), jnp.asarray(table), jnp.asarray(weight)
    )

    want_rows = np.asarray(table[ids], np.float64)
    var = (want_rows**2).mean(-1, keepdims=True)
    want = want_rows / np.sqrt(var + eps) * weight
    got = np.asarray(gathered.astype(jnp.float32)).reshape(TP, tokens, HIDDEN)
    for i in range(TP):
        np.testing.assert_allclose(got[i], want, rtol=2e-2, atol=2e-2)
    got_rows = np.asarray(residual.astype(jnp.float32)).reshape(tokens, HIDDEN)
    np.testing.assert_array_equal(got_rows, want_rows)


def _vocab_shard(rank: int, table: torch.Tensor):
    lo, hi = rank * (VOCAB_SHARDED // TP), (rank + 1) * (VOCAB_SHARDED // TP)
    return SimpleNamespace(
        weight=table[lo:hi].clone(),
        shard_indices=SimpleNamespace(org_vocab_start_index=lo, org_vocab_end_index=hi),
        num_added_embeddings=0,
        org_vocab_size=VOCAB_SHARDED,
        register_buffer=lambda name, value, persistent: None,
    )


def test_the_whole_table_is_the_ranks_shards_in_vocab_order(monkeypatch):
    """Whatever order the group lists its ranks in, the gathered table is
    the shards in vocab order, and it is bf16 again after the trip as bytes."""
    table = torch.randn(VOCAB_SHARDED, HIDDEN).to(torch.bfloat16)
    order = [3, 0, 7, 1, 6, 2, 5, 4]  # group rank -> vocab shard
    shards = [_vocab_shard(r, table) for r in order]
    me = shards[1]

    def gather_objects(out, obj, group):
        for i, s in enumerate(shards):
            lo = s.shard_indices.org_vocab_start_index
            out[i] = (lo, s.shard_indices.org_vocab_end_index)

    def gather(out, mine, group):
        for i, s in enumerate(shards):
            out[i].copy_(s.weight.view(torch.uint8))

    kept = {}
    me.register_buffer = lambda name, value, persistent: kept.update({name: value})
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_objects)
    monkeypatch.setattr(torch.distributed, "all_gather", gather)

    group = SimpleNamespace(world_size=TP, cpu_group=None)
    sequence_parallel.replicate_embedding_table(me, group)

    got = kept[sequence_parallel.TABLE_ATTR]
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got, table, rtol=0, atol=0)


def test_a_shard_with_padded_rows_is_not_gathered():
    table = torch.zeros(VOCAB_SHARDED, HIDDEN, dtype=torch.bfloat16)
    shard = _vocab_shard(0, table)
    shard.weight = torch.zeros(VOCAB_SHARDED // TP + 4, HIDDEN, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="padded or added rows"):
        sequence_parallel.replicate_embedding_table(shard, SimpleNamespace())


@pytest.mark.parametrize(
    ("padded", "quantized", "dp_vocab"),
    [(True, False, False), (False, True, False), (False, False, True)],
)
def test_an_embedding_the_table_cannot_be_gathered_from_keeps_it_off(
    monkeypatch, padded, quantized, dp_vocab
):
    """Every rank reads the same reason, so all of them decline before the
    gather starts rather than some waiting in it."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    monkeypatch.setenv("LIBTPU_INIT_ARGS", _flags())
    monkeypatch.setattr(sequence_parallel.ir_ops, "tpu_rms_norm_selected", lambda: True)
    model = _armable_model(monkeypatch)
    embedding = SimpleNamespace(
        quant_method=object() if quantized else UnquantizedEmbeddingMethod(),
        num_embeddings_padded=VOCAB_SHARDED + (64 if padded else 0),
        org_vocab_size=VOCAB_SHARDED,
    )
    if dp_vocab:
        setattr(embedding, sequence_parallel.dp_vocab_parallel.DP_VOCAB_ATTR, True)
    model.model.embed_tokens = embedding
    monkeypatch.setattr(
        sequence_parallel,
        "replicate_embedding_table",
        lambda *a: pytest.fail("gathered a table it cannot use"),
    )

    sequence_parallel.arm(object(), model, _vllm_config(), "mesh", TP, True)

    assert not sequence_parallel.shards_rows(8192)


def test_the_embedding_reads_the_whole_table_once_gathered(monkeypatch):
    """Every bucket's lookup takes the whole table without a TP sum once
    `arm` gathered it; before, vLLM's vocab-parallel embedding."""
    monkeypatch.setattr(sequence_parallel, "_ORIGINAL_EMBED", lambda *a: "stock")
    model = _Model()
    ids = torch.tensor([3, 0, 96, 3])

    got = sequence_parallel._embed_input_ids(model, ids)

    torch.testing.assert_close(got, model.embed.detach()[ids])
    del model.embed_tokens._buffers[sequence_parallel.TABLE_ATTR]
    assert sequence_parallel._embed_input_ids(model, ids) == "stock"


@pytest.mark.parametrize("with_residual", [False, True])
def test_the_norm_op_builds_on_the_mesh(with_residual):
    """torch_tpu accepts the op's JAX signature (`pallas.jax_op`)."""
    if len(jax.devices()) < TP:
        pytest.skip(f"needs {TP} devices, has {len(jax.devices())}")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:TP]), ("ep",))

    op = sequence_parallel._get_op(mesh, TP, 1e-5, with_residual)

    assert op is sequence_parallel._get_op(mesh, TP, 1e-5, with_residual)


@pytest.mark.parametrize("hot", [False, True])
def test_split_norm_body_routes_and_adds_the_dense_experts_to_its_rows(hot):
    """The real collectives on an 8-device mesh: `_split_norm_body` returns
    `_norm_body`'s normed rows packed with their routing, its residual rows
    plus `split_dense.dense` of
    this rank's normed rows (with this layer's whole dense weights), and
    `split_dense.route` of every rank's normed rows."""
    if len(jax.devices()) < TP:
        pytest.skip(f"needs {TP} devices, has {len(jax.devices())}")
    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import (
        split_dense,
    )

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:TP]), ("ep",))
    rows, eps, shared, k, w, experts, topk, layers = 16, 1e-5, 96, 2, 64, 16, 4, 3
    tokens = rows * TP
    rng = np.random.default_rng(3)

    def bf(*shape):
        return jnp.asarray(rng.standard_normal(shape) * 0.1, jnp.bfloat16)

    x, residual = bf(TP * tokens, HIDDEN), bf(TP * tokens, HIDDEN // TP)
    weight = jnp.asarray(rng.random(HIDDEN) + 0.5, jnp.float32)
    gate = jnp.asarray(rng.standard_normal((experts, HIDDEN)), jnp.float32)
    bias = jnp.asarray(rng.standard_normal(experts) * 0.1, jnp.float32)
    unread = [bf(TP, 8, 8) for _ in range(4)] + [jnp.int32(0)]
    stacked = [
        bf(TP * layers, shared, HIDDEN),
        bf(TP * layers, shared, HIDDEN),
        bf(TP * layers, k * w, HIDDEN),
        bf(TP * layers, k, w, HIDDEN),
    ]
    layer_slices = [bf(TP * HIDDEN, 8), bf(TP * 8, HIDDEN)]
    spec, rep = jax.sharding.PartitionSpec("ep"), jax.sharding.PartitionSpec()
    in_specs = (spec, spec, rep, rep, rep) + (spec,) * 4 + (rep,) + (spec,) * 6
    slots = (3, 7) if hot else ()
    statics = {
        "topk": topk,
        "weight_scale": 1.0,
        "scale": 2.5,
        "layer": 1,
        "hot_layer": 2 if hot else None,
        "slots": slots,
    }

    def run(body):
        fn = jax.shard_map(
            body, mesh=mesh, in_specs=in_specs, out_specs=(spec,) * 4, check_vma=False
        )
        args = (x, residual, weight, gate, bias, *unread, *stacked, *layer_slices)
        return jax.jit(fn)(*args)

    got = run(
        lambda *a: sequence_parallel._split_norm_body(*a, axis="ep", eps=eps, **statics)
    )

    def want_body(x, residual, weight, gate, bias, *rest):
        su, sd, hu, hd = rest[5:9]
        dense_weights = [su[1], sd[1]] + ([hu[2], hd[2]] if hot else [])
        gathered, new_rows = sequence_parallel._norm_body(
            x, residual, weight, axis="ep", eps=eps
        )
        tw, ti = split_dense.route(gathered, gate, bias, topk=topk, weight_scale=1.0)
        index = jax.lax.axis_index("ep")
        own = [
            jax.lax.dynamic_slice_in_dim(a, index * rows, rows)
            for a in (gathered, tw, ti)
        ]
        dense = split_dense.dense(*own, *dense_weights, scale=2.5, slots=slots)
        new_rows = new_rows.reshape(rows, HIDDEN).astype(jnp.float32) + dense.astype(
            jnp.float32
        )
        packed = split_dense.pack_routing(*own)
        packed = split_dense.as_token_rows(
            jax.lax.all_gather(packed, "ep", axis=0, tiled=True)
        )
        return packed, new_rows.astype(x.dtype).reshape(tokens, -1), tw, ti

    want = run(want_body)
    for i in (0, 2, 3):  # the packed normed rows and the routing: bit for bit
        np.testing.assert_array_equal(np.asarray(got[i]), np.asarray(want[i]))
    # XLA may fuse the dense experts' weighted sum differently in the two
    # programs: their float32 sums can round apart in the last bf16 bit.
    g, wnt = (np.asarray(a[1], np.float32) for a in (got, want))
    np.testing.assert_allclose(g, wnt, rtol=2**-7, atol=2**-7 * np.abs(wnt).max())


@pytest.mark.parametrize("hot", [False, True])
def test_the_split_norm_op_builds_on_the_mesh(hot):
    """torch_tpu accepts the op's JAX signature (`pallas.jax_op`)."""
    if len(jax.devices()) < TP:
        pytest.skip(f"needs {TP} devices, has {len(jax.devices())}")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:TP]), ("ep",))

    statics = {
        "topk": 6,
        "weight_scale": 1.0,
        "scale": 2.5,
        "layer": 0,
        "hot_layer": 0 if hot else None,
        "slots": (1, 2) if hot else (),
    }
    op = sequence_parallel._get_split_op(mesh, TP, 1e-5, **statics)

    assert op is sequence_parallel._get_split_op(mesh, TP, 1e-5, **statics)
