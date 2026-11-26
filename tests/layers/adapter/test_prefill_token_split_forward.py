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

import pytest
import torch
from vllm.model_executor.models import deepseek_v2

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental.fused_moe_prefill import (
    fused_moe_prefill_kernel_v2 as v2,
)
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
        self.config = SimpleNamespace(first_k_dense_replace=DENSE, moe_layer_freq=1)

    def embed_input_ids(self, input_ids):
        return self.embedding[input_ids]


class Split(prefill_token_split.TokenSplit):
    """TokenSplit with its three collectives on the rank threads."""

    def __init__(
        self,
        rank,
        group,
        slot,
        take=own,
        scatter=own,
        first_layer=DENSE,
        input_split=False,
        output_split=False,
    ):
        self.ranks = RANKS
        self.first_layer = first_layer
        self.input_split = input_split
        self.output_split = output_split
        self.edge = 128
        self.moe_slot = slot
        self.rotated = False
        self.fused_projection = False
        self._rank = rank
        self._own = take
        self._gather = lambda x: put_back(group.exchange(rank, x))
        self._scatter = lambda x: scatter(group.all_reduce(rank, x), rank)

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
@pytest.mark.parametrize("tokens,chunk_tokens", [(256, 2048), (384, 128)])
def test_split_forward_matches_today(upstream, monkeypatch, tokens, chunk_tokens):
    monkeypatch.setattr(v2, "_COMBINE_CHUNK_TOKENS", chunk_tokens)
    results = _run(tokens)
    today0 = results[0][0]
    assert today0.shape == (tokens, H)
    for today, split in results:
        torch.testing.assert_close(today, today0, rtol=0, atol=0)
        assert split.shape == (tokens, H)
        torch.testing.assert_close(split, today, rtol=1e-12, atol=1e-12)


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


@pytest.mark.parametrize(
    ("split", "ep", "scatter", "gather", "error"),
    [
        (False, False, False, False, None),
        (True, True, True, True, None),
        (True, False, True, False, "SCATTER needs TPU_PREFILL_SEQ_PARALLEL_EP=1"),
        (True, False, False, True, "GATHER needs TPU_PREFILL_SEQ_PARALLEL_EP=1"),
        (False, True, False, False, "_EP needs TPU_PREFILL_SEQ_PARALLEL=1"),
    ],
)
def test_ep_switches_need_the_split(monkeypatch, split, ep, scatter, gather, error):
    """A switch set without the one it builds on fails at platform activation,
    before the forward is patched."""
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL", split)
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP", ep)
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_SCATTER", scatter)
    monkeypatch.setattr(envs, "TPU_PREFILL_SEQ_PARALLEL_EP_ROTATED_GATHER", gather)
    if error is None:
        prefill_token_split.check_env()
        return
    monkeypatch.setattr(prefill_token_split, "_UPSTREAM_MODEL_FORWARD", None)
    forward = deepseek_v2.DeepseekV2Model.forward
    with pytest.raises(ValueError, match=error):
        prefill_token_split.maybe_patch_deepseek_v2()
    assert deepseek_v2.DeepseekV2Model.forward is forward


# Pipeline parallelism: two stages of RANKS TP ranks each, layers [0, 3) and
# [3, 5) (the first MoE layer, 2, on the first stage), handed over by the real
# PPWave on a fake ring per TP column.
PP_START = (0, DENSE + 1)
PP_END = (DENSE + 1, DENSE + MOE)
PP_BUCKETS = (64, 256, 264, 384)


class _Ring:
    """Two pipeline stages of one TP column: a launch completes once both
    stages issued it, and stage r receives stage r-1's block (closed cycle)."""

    def __init__(self):
        self.count = [0, 0]
        self.slots = {}
        self.cv = threading.Condition()

    def launch(self, stage, carried):
        with self.cv:
            pos = self.count[stage]
            self.slots[(stage, pos)] = tuple(x.clone() for x in carried)
            self.count[stage] += 1
            self.cv.notify_all()
            if not self.cv.wait_for(lambda: min(self.count) > pos, timeout=120):
                raise TimeoutError(f"stage {stage} launch {pos} never paired")
            return tuple(x.clone() for x in self.slots[((stage + 1) % 2, pos)])


def _cast(w, dtype):
    if isinstance(w, torch.Tensor):
        return w.to(dtype)
    if isinstance(w, dict):
        return {k: _cast(v, dtype) for k, v in w.items()}
    return [_cast(v, dtype) for v in w]


def _pp_waves(monkeypatch, split_on, dtype):
    """waves[stage][rank]: the real PPWave of TP rank `rank` of `stage`."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import pp_wave

    current = {}
    rings = [_Ring() for _ in range(RANKS)]
    monkeypatch.setattr(pp_wave, "get_or_create_pp_mesh", lambda: None)
    monkeypatch.setattr(
        pp_wave,
        "pp_permute_op",
        lambda mesh, num_tensors=1: (
            lambda *xs, ring=rings[current["rank"]], stage=current["stage"]: (
                ring.launch(stage, xs)
            )
        ),
    )
    monkeypatch.setattr(pp_wave, "_launch_now", lambda op, carried: op(*carried))
    monkeypatch.setattr(
        parallel_state,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=current["stage"], world_size=2),
    )
    template = {
        "hidden_states": ((H,), dtype),
        "residual": ((H,), dtype),
    }
    probe = Split(0, None, None)
    kwargs = {}
    if split_on:
        kwargs = dict(
            hidden_rows=probe.handoff_rows,
            hidden_max_rows=max(probe.handoff_rows(n) for n in PP_BUCKETS),
        )
    waves = [[None] * RANKS for _ in range(2)]
    for stage in range(2):
        for rank in range(RANKS):
            current.update(stage=stage, rank=rank)
            waves[stage][rank] = pp_wave.PPWave(
                torch.device("cpu"), max(PP_BUCKETS), template, **kwargs
            )
    _BUFFER_ROWS[split_on] = waves[0][0].zeros[0].shape[0]
    return waves


_BUFFER_ROWS: dict[bool, int] = {}


def _run_pp(monkeypatch, split_on, dtype):
    """Per bucket: per stage and rank (stage output or final hidden states,
    the hidden-state rows the hand-off carried)."""
    waves = _pp_waves(monkeypatch, split_on, dtype)
    w = _cast(_weights(), dtype)
    groups = [Group(), Group()]
    local = threading.local()
    single = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    # _single_stage's threads see one stage holding every layer.
    monkeypatch.setattr(
        deepseek_v2, "get_pp_group", lambda: getattr(local, "pp", single)
    )
    results = {n: [[None] * RANKS for _ in range(2)] for n in PP_BUCKETS}
    errors = []

    def rank_main(stage, rank):
        try:
            local.pp = SimpleNamespace(
                is_first_rank=stage == 0, is_last_rank=stage == 1
            )
            slot = PrequantSlot()
            model = Model(w, rank, groups[stage], slot)
            model.start_layer, model.end_layer = PP_START[stage], PP_END[stage]
            for index in range(len(model.layers)):
                if not model.start_layer <= index < model.end_layer:
                    model.layers[index] = None  # PPMissingLayer: never touched
            if split_on:
                split = Split(
                    rank,
                    groups[stage],
                    slot,
                    first_layer=max(DENSE, model.start_layer),
                    input_split=stage > 0,
                    output_split=stage == 0,
                )
                setattr(model, prefill_token_split.TOKEN_SPLIT_ATTR, split)
            wave = waves[stage][rank]
            for tokens in PP_BUCKETS:
                input_ids = torch.randint(
                    0, 512, (tokens,), generator=torch.Generator().manual_seed(1)
                )
                positions = torch.arange(tokens, dtype=dtype)
                received = wave.start_forward(tokens)
                carried = None
                if received is not None:
                    assert received["hidden_states"].shape == (tokens, H)
                    carried = wave.hidden_rows(tokens)
                out = prefill_token_split._model_forward(
                    model, input_ids, positions, received
                )
                if stage == 0:
                    wave.end_forward(out.tensors, tokens)
                    out = out["hidden_states"] + out["residual"]
                else:
                    wave.end_forward(None, tokens)
                results[tokens][stage][rank] = (out, carried)
            wave.settle()
        except BaseException as e:  # noqa: BLE001 - re-raised below
            errors.append(e)
            for g in groups:
                g.barrier.abort()

    threads = [
        threading.Thread(target=rank_main, args=(s, r))
        for s in range(2)
        for r in range(RANKS)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


def _single_stage(tokens, dtype):
    """PP=1, split off: rank 0's final hidden states."""
    w = _cast(_weights(), dtype)
    group = Group()
    out = [None] * RANKS
    input_ids = torch.randint(
        0, 512, (tokens,), generator=torch.Generator().manual_seed(1)
    )
    positions = torch.arange(tokens, dtype=dtype)

    def rank_main(rank):
        model = Model(w, rank, group, PrequantSlot())
        out[rank] = deepseek_v2.DeepseekV2Model.forward(
            model, input_ids, positions, None
        )

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(RANKS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out[0]


def _close(got, want, dtype):
    """f64: elementwise to 1e-12. bf16: the stacks round in another order
    (o_proj's reduce-scatter, rows per matmul), which a random-weight
    residual stream amplifies on a few rows, so the bar is the relative
    Frobenius error."""
    got, want = got.double(), want.double()
    if dtype == torch.float64:
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
    else:
        rel = ((got - want).norm() / want.norm()).item()
        assert rel < BF16_REL, rel


BF16_REL = 2e-2


def _errors(got, want):
    """(max abs, relative Frobenius) error of got against want."""
    got, want = got.double(), want.double()
    return (
        (got - want).abs().max().item(),
        ((got - want).norm() / want.norm()).item(),
    )


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16], ids=["f64", "bf16"])
def test_split_pipeline_matches_unsplit(upstream, monkeypatch, dtype):
    """PP=2 with the split on vs off vs PP=1: the stage boundary (the sum the
    hand-off carries) and the final hidden states agree, for split buckets
    (256; 384 in three chunk blocks), a bucket the TP ranks do not divide
    (264) and one below the edge (64); a split bucket hands on a core's rows
    only."""
    monkeypatch.setattr(v2, "_COMBINE_CHUNK_TOKENS", 128)
    on = _run_pp(monkeypatch, True, dtype)
    off = _run_pp(monkeypatch, False, dtype)
    # The hand-off buffer holds the largest bucket that does not split (264)
    # rather than the largest bucket (384).
    assert {True: 264, False: max(PP_BUCKETS)} == _BUFFER_ROWS
    report = {}
    for tokens in PP_BUCKETS:
        split = tokens > 128 and tokens % RANKS == 0
        single = _single_stage(tokens, dtype)
        boundary_off = off[tokens][0][0][0]
        assert boundary_off.shape == (tokens, H)
        rows = [on[tokens][0][r][0] for r in range(RANKS)]
        boundary_on = put_back(rows) if split else rows[0]
        assert rows[0].shape == ((tokens // RANKS) if split else tokens, H)
        for r in range(RANKS):
            assert on[tokens][1][r][1] == (tokens // RANKS if split else tokens)
            assert off[tokens][1][r][1] == tokens
        final_off = off[tokens][1][0][0]
        _close(final_off, single, dtype)
        _close(boundary_on, boundary_off, dtype)
        for r in range(RANKS):
            final_on = on[tokens][1][r][0]
            assert final_on.shape == (tokens, H)
            _close(final_on, final_off, dtype)
            _close(final_on, single, dtype)
        report[tokens] = dict(
            boundary=_errors(boundary_on, boundary_off),
            final_vs_pp2_off=_errors(on[tokens][1][0][0], final_off),
            final_vs_pp1_off=_errors(on[tokens][1][0][0], single),
        )
    print(f"\nPP2 split-on errors (max abs, rel Frobenius), {dtype}: {report}")


def _stage_model(start, end, first=DENSE, layers=DENSE + MOE):
    moe = type("MoE", (), {})
    return SimpleNamespace(
        start_layer=start,
        end_layer=end,
        layers=[
            SimpleNamespace(mlp=moe() if i >= first else object())
            for i in range(layers)
        ],
        config=SimpleNamespace(first_k_dense_replace=first, moe_layer_freq=1),
    ), moe


@pytest.mark.parametrize(
    "stage,start,end,error",
    [
        (0, 0, 3, None),
        (1, 3, 5, None),
        (0, 0, 2, "ends at layer 2, before the first MoE layer 2"),
        (1, 2, 5, "starts at layer 2, not after the first MoE layer 2"),
    ],
)
def test_pipeline_refusal(monkeypatch, stage, start, end, error):
    """The split must start on the first stage, so every hand-off is split."""
    import vllm.distributed

    from vllm_torchtpu.distributed import mesh_utils

    model, moe = _stage_model(start, end)
    monkeypatch.setattr(deepseek_v2, "DeepseekV2MoE", moe)
    monkeypatch.setattr(mesh_utils, "get_pipeline_stage", lambda: (stage, 2))
    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: RANKS
    )
    reason = prefill_token_split._pipeline_refusal(model)
    if error is None:
        assert reason is None
    else:
        assert error in reason


@pytest.mark.parametrize(
    "mine,theirs,error",
    [
        ((16, 128), (16, 128), None),
        ((16, 128), None, "keeps today's path"),
        ((16, 128), (16, 256), "split differently"),
    ],
)
def test_stages_agree(monkeypatch, mine, theirs, error):
    """A stage arms only when every stage armed alike."""
    import vllm.distributed

    monkeypatch.setattr(
        vllm.distributed,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=2, cpu_group=None),
    )

    def gather(seen, obj, group=None):
        seen[0], seen[1] = obj, theirs

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    split = SimpleNamespace(ranks=mine[0], edge=mine[1])
    reason = prefill_token_split._stages_agree(split, None)
    if error is None:
        assert reason is None
    else:
        assert error in reason


_PLANE = [(((c >> 1) & 1, (c >> 2) & 1, 1), c & 1) for c in (5, 0, 7, 2, 4, 1, 6, 3)]
_SLICE = [
    (((c >> 1) & 1, (c >> 2) & 1, (c >> 3) & 1), c & 1) for c in reversed(range(16))
]
# 8 cores on 4 chips that span all three axes: no plane.
_SKEW = [
    (coords, core)
    for coords in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1))
    for core in (0, 1)
]


@pytest.mark.parametrize(
    "places,cores",
    [(_PLANE, 8), (_SLICE, 16), (_SKEW, None)],
    ids=["stage-plane", "slice", "not-a-plane"],
)
def test_stage_mesh_takes_the_rotated_collectives(monkeypatch, places, cores):
    """TPU_PREFILL_ROTATED_COLLECTIVES with the split inside a pipeline stage:
    the stage's 8-core EP mesh, whose ranks report a 2x2 plane of the slice,
    arms the rotated collectives with 8-core peer tables, as PP=1's 16-core
    mesh arms 16-core ones; 8 cores off a plane keep XLA's."""
    import jax

    from vllm_torchtpu.distributed import ep_mesh
    from vllm_torchtpu.kernels.experimental import rotated_collectives
    from vllm_torchtpu.layers.adapter import small_all_reduce_op

    n = len(places)
    seen = [
        dict(mesh_index=m, id=100 + m, coords=places[m][0], core=places[m][1])
        for m in reversed(range(n))
    ]
    me = SimpleNamespace(id=100, coords=places[0][0], core_on_chip=places[0][1])
    monkeypatch.setattr(jax, "local_devices", lambda: [me])
    monkeypatch.setattr(small_all_reduce_op, "_gather", lambda mine: list(seen))
    monkeypatch.setattr(small_all_reduce_op, "_RANK", object())
    monkeypatch.setattr(ep_mesh, "ep_mesh_index", lambda: 0)
    devices = SimpleNamespace(flat=[SimpleNamespace(id=100 + m) for m in range(n)])
    mesh = SimpleNamespace(size=n, devices=devices)

    found = prefill_token_split._rotated_places(mesh)
    if cores is None:
        assert found is None
        return
    assert found == places
    for kind in ("reduce_scatter", "all_gather"):
        table = rotated_collectives.peer_table(found, kind)
        assert rotated_collectives.table_cores(table) == cores
