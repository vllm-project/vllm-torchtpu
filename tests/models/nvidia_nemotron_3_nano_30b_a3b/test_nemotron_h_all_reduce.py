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
"""NemotronH's decode all-reduce (adapter/all_reduce.py) on a stand-in TP8 group.

The Pallas op needs the 8-device mesh, so a stub sums the ranks' padded
partials in mesh order the way the kernel does; the mesh, the EP group and the
CPU-group gather are stand-ins too. What runs for real: which tensors take the
op, the padding around it, and the start-up self-test's check.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.adapter import all_reduce
from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.model import (
    NemotronHForCausalLM,
)

WORLD, HIDDEN, MAX_SEQS = 8, 2688, 32


class _StubOp:
    """The op over WORLD ranks: rank `me` holds `x`, the others
    `peers(spec, r)` cut to hidden; f32 sum in rank order, rounded to bf16."""

    def __init__(self, peers):
        self.peers, self.calls = peers, []

    def __call__(self, x, rank):
        assert x.shape[1] == HIDDEN and x.dtype == torch.bfloat16
        self.calls.append(x)
        spec = all_reduce.two_shot.AllReduceSpec(WORLD, x.shape[0], 3072, 16, 128)
        me = int(rank.reshape(()))
        parts = [
            x if r == me else self.peers(spec, r)[:, :HIDDEN] for r in range(WORLD)
        ]
        acc = torch.zeros(x.shape, dtype=torch.float32)
        for p in parts:
            acc += p.float()
        return acc.to(torch.bfloat16)


def _setup(monkeypatch, peers, *, max_num_seqs=MAX_SEQS, mesh_index=3):
    from vllm.distributed import parallel_state

    tp = SimpleNamespace(world_size=WORLD, ranks=list(range(WORLD)), cpu_group=None)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(all_reduce, "get_ep_group", lambda: tp)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: WORLD)
    monkeypatch.setattr(all_reduce, "build_ep_mesh", lambda: "mesh")
    monkeypatch.setattr(all_reduce, "ep_mesh_index", lambda: mesh_index)
    monkeypatch.setattr(
        all_reduce,
        "_gather",
        lambda group, obj: [r if obj == mesh_index else obj for r in range(WORLD)],
    )
    monkeypatch.setattr(
        all_reduce.two_shot,
        "make_spec",
        lambda n, m, h: all_reduce.two_shot.AllReduceSpec(n, m, h, 16, 128),
    )
    monkeypatch.setattr(all_reduce, "_OPS", {})
    monkeypatch.setattr(all_reduce, "_build_op", lambda *args: _StubOp(peers))
    monkeypatch.setattr(all_reduce.sequence_parallel, "_norms", lambda backbone: [])
    sp = all_reduce.sequence_parallel
    flags = [f"{k}={v}" for k, v in sp.SPARSE_CORE_FLAGS.items()]
    flags.append(f"{sp.ALL_GATHER_OFFLOAD_FLAG}=33554432")
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(flags))
    monkeypatch.setattr(all_reduce, "_get_partial_op", lambda mesh, hidden: _identity)
    impl = all_reduce.DecodeAllReduce()
    monkeypatch.setattr(sp.ir_ops, "tpu_rms_norm_selected", lambda: True)
    monkeypatch.setattr(all_reduce.decode_experts, "count_moe_layers", lambda m: 0)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(hidden_size=HIDDEN),
            enable_prompt_embeds=False,
            dtype=torch.bfloat16,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        speculative_config=None,
    )
    monkeypatch.setattr(sp, "_get_embed_op", lambda *args: "embed_op")
    monkeypatch.setattr(sp, "_table_refusal", lambda embedding: None)
    monkeypatch.setattr(sp, "replicate_embedding_table", lambda embedding, group: None)
    model = torch.nn.Module()
    model.model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=HIDDEN),
        layers=[SimpleNamespace(norm=SimpleNamespace(variance_epsilon=1e-5))],
        start_layer=0,
        embed_tokens=SimpleNamespace(),
    )
    ranks = impl.setup(model, config, torch.device("cpu"))
    return impl, ranks


def _identity(x, rank):
    return x


def _selftest_peers(spec, r):
    return torch.from_numpy(all_reduce.two_shot.selftest_inputs(spec)[r]).to(
        torch.bfloat16
    )


def test_padded_width_is_whole_lane_tiles_per_rank():
    assert all_reduce.padded_width(2688, 8) == 3072
    assert all_reduce.padded_width(3072, 8) == 3072
    assert all_reduce.padded_width(2048, 16) == 2048


def test_setup_checks_every_decode_row_count(monkeypatch):
    impl, ranks = _setup(monkeypatch, _selftest_peers)

    assert ranks == tuple(range(WORLD))
    assert (impl.tile, impl.max_rows, impl.width) == (16, 32, 3072)
    assert [c.shape[0] for c in impl._op.calls] == [16, 32]  # the self-tests


def test_self_tests_stop_at_the_kernel_cap(monkeypatch):
    impl, _ = _setup(monkeypatch, _selftest_peers, max_num_seqs=256)

    assert impl.max_rows == all_reduce.MAX_ROWS
    assert [c.shape[0] for c in impl._op.calls] == list(range(16, 65, 16))


def test_fewer_seqs_than_a_row_tile_declines(monkeypatch):
    impl, ranks = _setup(monkeypatch, _selftest_peers, max_num_seqs=8)

    assert ranks is None


def test_setup_arms_the_moe_layers(monkeypatch):
    armed = []
    monkeypatch.setattr(
        all_reduce.decode_experts,
        "arm_layer_all_reduce",
        lambda model, impl: armed.append((model, impl)),
    )
    impl, _ = _setup(monkeypatch, _selftest_peers)

    assert len(armed) == 1 and armed[0][1] is impl
    assert (impl.mesh, impl.n) == ("mesh", WORLD)


@pytest.fixture(autouse=True)
def _disarm_sequence_parallel():
    yield
    all_reduce.sequence_parallel.disarm()


@pytest.mark.parametrize("rows", [32, 1016, 8192])
def test_every_bucket_takes_the_op(monkeypatch, rows):
    torch.manual_seed(0)
    partials = [torch.randn(rows, HIDDEN).to(torch.bfloat16) for _ in range(WORLD)]
    impl, _ = _setup(monkeypatch, _selftest_peers)
    all_reduce.sequence_parallel.disarm()
    op = impl._op
    op.peers = lambda spec, r: partials[r]

    out = impl.all_reduce(tuple(range(WORLD)), partials[3])

    expected = torch.zeros(rows, HIDDEN)
    for p in partials:
        expected += p.float()
    assert torch.equal(out, expected.to(torch.bfloat16))
    assert op.calls[-1] is partials[3]


@pytest.mark.parametrize(
    ("rows", "deferred"), [(32, False), (1016, False), (8192, True)]
)
def test_split_residual_buckets_return_the_partial(monkeypatch, rows, deferred):
    """Setup arms `sequence_parallel`; a bucket it admits (>= 128 rows per rank,
    a multiple of the TP size) returns this rank's partial for the next
    layer's reduce-scatter, the others are summed."""
    impl, _ = _setup(monkeypatch, _selftest_peers)
    op = impl._op
    op.peers = lambda spec, r: torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
    x = torch.ones(rows, HIDDEN, dtype=torch.bfloat16)
    calls = len(op.calls)

    out = impl.all_reduce(tuple(range(WORLD)), x)

    assert (out is x) == deferred
    assert len(op.calls) == calls + (not deferred)


def test_a_declined_setup_disarms_the_split_residual(monkeypatch):
    _setup(monkeypatch, _selftest_peers)
    assert all_reduce.sequence_parallel.shards_rows(8192)

    _setup(monkeypatch, _selftest_peers, max_num_seqs=8)

    assert not all_reduce.sequence_parallel.shards_rows(8192)


@pytest.mark.parametrize(
    "x",
    [
        torch.zeros(16, HIDDEN, dtype=torch.float32),  # not bf16
        torch.zeros(16, 4096, dtype=torch.bfloat16),  # another width
        torch.zeros(16, dtype=torch.bfloat16),  # not [rows, hidden]
    ],
)
def test_other_tensors_keep_vllm_all_reduce(monkeypatch, x):
    impl, _ = _setup(monkeypatch, _selftest_peers)

    assert impl.all_reduce(tuple(range(WORLD)), x) is None


def test_a_wrong_sum_fails_setup(monkeypatch):
    def wrong(spec, r):
        return _selftest_peers(spec, (r + 1) % WORLD if r == 0 else r)

    with pytest.raises(RuntimeError, match="self-test failed"):
        _setup(monkeypatch, wrong)


def test_without_an_ep_group_equal_to_tp_it_declines(monkeypatch):
    from vllm.distributed import parallel_state

    tp = SimpleNamespace(world_size=WORLD, ranks=list(range(WORLD)), cpu_group=None)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(all_reduce, "get_ep_group", lambda: None)

    assert all_reduce.DecodeAllReduce().setup(None, None, None) is None


def test_model_supplies_it():
    from vllm_torchtpu.distributed.tpu_communicator import SupportsModelAllReduce

    assert issubclass(NemotronHForCausalLM, SupportsModelAllReduce)
    assert isinstance(
        NemotronHForCausalLM.get_model_all_reduce(None), all_reduce.DecodeAllReduce
    )


def test_the_partial_op_builds_on_the_mesh():
    """torch_tpu accepts the unreduced op's JAX signature (`pallas.jax_op`)."""
    import jax
    import numpy as np

    if len(jax.devices()) < WORLD:
        pytest.skip(f"needs {WORLD} devices, has {len(jax.devices())}")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:WORLD]), ("ep",))

    assert all_reduce._build_partial_op(mesh, HIDDEN) is not None
