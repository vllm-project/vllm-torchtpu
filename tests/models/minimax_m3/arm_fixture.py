# SPDX-License-Identifier: Apache-2.0
"""CPU arm-path fixture for the MiniMax M3 decode megakernel (MKB): builds the REAL MiniMax M3 model classes for rank
0 of the served TP8 / DCP2 / EP8 topology under a served env, runs the server's load-time post-processing and arms
the MKB, so a load-time refusal or attribute error shows up on CPU instead of after a TPU GSM job's weight load.

    python tests/models/minimax_m3/arm_fixture.py <env-file> [--layers N] [--trace] [--aot] [KEY=VALUE ...]

<env-file>: any text holding the server env as KEY=VALUE items, e.g. the `sub_v2.py <sha> sc ws3b gsm --dry` print
(a `cdk job create ...` line); parsed with mkb/tools/env_gate.parse_env. Extra KEY=VALUE items override it. The vLLM
arguments (DCP size, KV cache dtype, spec tokens, KV offload) come from the same text.

What runs (tpu_runner.load_model order): get_tpu_quantization_config -> the vLLM dummy loader's load_model (real
model __init__, dummy weights, every quant method's process_weights_after_loading, the model's own hook:
norm_hoist.hoist) -> set_aux_hidden_state_layers (as the DSpark drafter) -> mkb_layout.arm (RESTACK) ->
mega_moe.arm (MEGA_MOE_MAX_TOKENS) -> mkb_backbone.arm -> arm_route_large -> arm_ws. jax_ops are really
constructed (JAX on CPU, 8 host devices); nothing is compiled. Prints "ARM OK ..." and exits 0, or prints the first
exception's traceback and exits 1.

The model is cut to --layers decoder layers (default 12: layers 0..3 served, 4..11 = two whole 4-layer periods of
the WS program); every other size (hidden, heads, experts, vocab, quant formats) is the real MiniMax-M3.1-Flash
config (embedded below, from the checkpoint's config.json).

Stubs (infrastructure only; no model code and no model-dependent check is patched). Each one is also printed
with the result:
  1. vLLM parallel groups: parallel_state._WORLD/_TP/_DCP/_PP/_DP/_EP/_PCP/... are _FakeGroup objects for rank 0
     (world 8 [0..7], TP 8 [0..7], DCP 2 [0, 1], EP 8 [0..7], PP / DP / PCP 1). An unstubbed GroupCoordinator
     attribute raises.
  2. torch.distributed collectives on those groups' handles (_FakePG): every rank contributes this rank's tensor
     (all_gather / all_gather_into_tensor copy it, SUM all_reduce scales by the group size, broadcast / barrier are
     no-ops); dist.get_rank / get_world_size of the uninitialized default world are 0 / 8. (Load-time users:
     local_index_q.prepare's CPU all_gather of the index_q columns.)
  3. Device type: torch PrivateUse1 is renamed "tpu" (torch_tpu only does that when it finds TPU hardware) so the
     TPU platform's DeviceConfig builds; the model is built with device_config.device = cpu.
     torch.accelerator.empty_cache is a no-op (the renamed backend has no allocator). TORCH_TPU_TOPOLOGY defaults
     to 2x2x1 (the served host; TpuPlatform otherwise asks the PCI scan).
  4. torch_tpu jax_op calls with CPU tensors (load-time weight transforms: the NVFP4 fp4 requant, the dual-layout
     TP expert copy) run the op's registered fake kernel and return zero-filled outputs of its shapes / dtypes
     (torch_tpu's default fake exports the JAX function, so signature / shape errors still raise). The counts per
     op are printed. jax_op CONSTRUCTION (every MKB / WS op arm builds) is real.
  5. pallas_all_reduce._ARMED: a rank-ordered record over a ("x",) JAX mesh of the 8 CPU devices (the server
     builds it in pallas_all_reduce.arm with collectives and TPU self-tests). armed_for / armed_rank are the real
     functions reading it.
  6. --trace only: after arm, every torch tensor reachable from the model / plan / KV caches / vllm_torchtpu
     module-level holders becomes a storage-less FakeTensor on device "tpu" (model code dispatches on
     device.type == "tpu"); the step inputs are fake "tpu" tensors. Traced collectives are vLLM's own custom ops
     (torch.ops.vllm.all_reduce / all_gather / reduce_scatter, whose fakes give the shapes). The jax_op
     registrations a TPU load makes eagerly but a CPU load skips (moe_redundant assign / moves ops, gated on the
     weights' device; tpu_runner._initialize_quantization_kernels' matmul ops) are made before the trace.

--trace: for the served decode buckets inside the MKB window (mkb_range_window) plus one below and one above,
Dynamo traces MiniMaxM3Model.forward with torch.compile(fullgraph=True, dynamic=False) and input_ids /
positions dim 0 marked dynamic (vLLM _mark_dynamic_inputs; backed_size_oblivious when compile_sizes has 1). The
forward context holds tpu_runner._dummy_run's warmup batch (pre-KV-init AttentionMetadata: T zeros, one token per
request, pure decode, num_reqs as num_reqs_max_model_len); the KV caches are bound as allocate_layer_kv_stacks
stacks of --blocks pages. The backend runs AOTAutograd over the graph (fake tensors: the jax_op fakes run) and
never executes it. A bucket passes when its graph and guards are built; a pinned token dim raises
ConstraintViolationError ("Constraints violated"). Every bucket is reported; exit 1 if any fails.

  7. --aot only: jax.shard_map / pallas.jax_op are wrapped to RECORD what arm builds (behavior unchanged);
     pltpu.get_tpu_info returns the tpu7x chip info when no TPU runtime answers.

--aot: the --trace graphs at every decode bucket <= 128 plus every WS bucket give each pallas MKB / Kernel A call's
per-rank operands; each op's recorded shard_map body is rebuilt over tpu7x:2x2x1 topology devices
(jax.experimental.topologies, ALLOW_MULTIPLE_LIBTPU_LOAD) with its own partition specs and compiled under the
served LIBTPU_INIT_ARGS (recipe default + the dry file's LIBTPU_EXTRA_ARGS, set before libtpu loads) and the served
env. Geometry: block table width = the cache spec's max_num_blocks_per_req (DCP sharded), num_reqs as the runner,
KV stacks of --blocks pages (default 512, meta tensors) and the fixture's 12 layers (program l8: stack rows / period
count do not move VMEM; the ws3b T96 OOM reproduces byte-exact). Prints COMPILE_OK (temp bytes) or FAIL (first
VMEM / error line) per (op, T); exit 1 on any FAIL.

Not run: profile_run / KV cache allocation (arm runs before them; the KV caches are the empty placeholders, as at
the real arm), the DSpark draft model (only its config: decode rows, aux layers), torch.compile, TPU compiles.

Recipe defaults (RECIPE_DEFAULTS) fill the server env items the recipe sets itself (c48c64.jsonnet serverEnv);
the env file's items override them.
"""

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(REPO, "src")

# Server env the recipe sets on top of the desc's items (c48c64.jsonnet serverEnv defaults that matter at load).
RECIPE_DEFAULTS = {
    "FUSED_MOE_DECODE_KERNEL": "1",  # on with a speculative config
    "FUSED_MOE_DECODE_KERNEL_MAX_TOKENS": "256",
    "MOE_REQUANTIZE_BLOCK_SIZE": "128",
    "TPU_ROPE_CACHE_TRUNCATE": "1",
    "TPU_ROPE_CACHE_ROW_MAJOR": "1",
    "TPU_RPA_DECODE_BATCHED": "1",
    "TPU_MOE_SKIP_PADDED_TOKENS": "1",
    "ONEHOT_MOE_PERMUTE_THRESHOLD": "2048",
    "USE_MOE_FUSED_EP_KERNEL": "1",
    "MOE_FUSED_EP_KERNEL_IMPL": "v2",
    "MOE_FUSED_EP_KERNEL_MIN_TOKENS": "1024",
    "TPU_MOE_FUSED_EP_STEP_MIN_TOKENS": "64",
    "TPU_MOE_FUSED_EP_ASYNC_ROW_GATHER": "0",  # 0 with a speculative config
    "TPU_MOE_ROUTER_TOPK": "rowmax",
    "RAGGED_GATHER_REDUCE_VERSION": "v3",
    "USE_BATCHED_RPA_LONGCTX": "1",
    "VLLM_TPU_BLOCK_MAJOR_KV": "0",
    "VLLM_KV_CACHE_LAYOUT": "NHD",
    "MODEL_IMPL_TYPE": "vllm",
    "USE_MOE_SPARSE_CORE": "1",
    "TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL": "0",
    "TPU_ATTN_MOE_OVERLAP": "0",  # 0 with USE_MOE_FUSED_EP_KERNEL != 0
    "TPU_SAMPLER_TOPK_CANDIDATES": "64",
    "TPU_MOE_SINGLE_SORT": "1",
    "TPU_MOE_DENSE_EXPERT_THRESHOLD": "0",
    "TPU_MOE_SEQUENCE_PARALLEL": "0",
    "TPU_ACCELERATOR_TYPE": "tpu7x",
}

# MiniMax-M3.1-Flash config.json (text_config + quantization_config); the per-layer lists are cut to the layer count.
TEXT_CONFIG = {
    "hidden_size": 6144, "intermediate_size": 3072, "num_hidden_layers": 60, "num_attention_heads": 64,
    "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 200064, "max_position_embeddings": 1048576,
    "rms_norm_eps": 1e-06, "use_gemma_norm": True, "attention_output_gate": False, "rope_theta": 10000000,
    "rotary_dim": 64, "partial_rotary_factor": 0.5, "hidden_act": "swigluoai", "use_qk_norm": True,
    "tie_word_embeddings": False, "dense_intermediate_size": 12288, "shared_intermediate_size": 3072,
    "num_local_experts": 128, "num_experts_per_tok": 4, "n_shared_experts": 1, "scoring_func": "sigmoid",
    "use_routing_bias": True, "moe_layer_freq": [0, 0, 0] + [1] * 57, "qk_norm_type": "per_head",
    "swiglu_alpha": 1.702, "swiglu_limit": 7.0, "routed_scaling_factor": 2.0,
    "sparse_attention_config": {
        "use_sparse_attention": True, "sparse_index_dim": 128, "sparse_num_index_heads": 4, "sparse_topk_blocks": 16,
        "sparse_block_size": 128, "sparse_score_type": "max", "sparse_init_block": 0, "sparse_local_block": 1,
        "sparse_attention_freq": [1] * 60, "sparse_disable_index_value": [1] * 60,
    },
    "architectures": ["MiniMaxM3SparseForCausalLM"],
}
QUANT_CONFIG = {
    "quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32], "group_size": 16,
    "moe_quant_algo": "NVFP4", "moe_quant_format": "nvfp4-pack-quantized",
    "ignored_layers": [f"language_model.model.layers.{i}.block_sparse_moe.gate" for i in range(3, 60)]
    + ["lm_head", "model.embed_tokens", "multi_modal_projector", "patch_merge_mlp", "vision_tower"],
}
# The checkpoint's DSpark drafter (dspark/config.json text_config items on top of TEXT_CONFIG).
DSPARK_TEXT = {
    "architectures": ["DSparkMiniMaxDraftModel"], "num_hidden_layers": 5, "moe_layer_freq": [0] * 5,
    "sparse_attention_config": None, "dspark_block_size": 7, "dspark_markov_rank": 256,
    "dspark_markov_head_type": "vanilla", "dspark_aux_gemm_precision": "bf16", "dspark_noise_token_id": 200058,
    "dspark_use_dense_ffn": True, "dspark_ffn_hidden_size": 12288, "dspark_target_layer_ids": [0, 1, 2, 3, 4],
    "dspark_config": {"markov_rank": 256, "markov_head_type": "vanilla", "mask_token_id": 200058,
                      "hybrid_context_fusion": False, "aux_gemm_precision": "bf16", "use_dense_ffn": True,
                      "ffn_hidden_size": 12288},
    "dspark_hybrid_context_fusion": False,
    "dflash_config": {"num_hidden_layers": 5, "num_target_layers": 5, "context_source": "target_layers",
                      "block_size": 7, "mask_token_id": 200058, "target_layer_ids": [0, 1, 2, 3, 4],
                      "layer_types": ["sliding_attention"] * 5, "sliding_window": 4096},
    "enable_confidence_head": True, "confidence_head_with_markov": True, "num_nextn_predict_layers": 0,
    "use_mtp": False, "num_mtp_modules": 0, "layer_types": ["sliding_attention"] * 5, "sliding_window": 4096,
    "v_head_dim": 128, "swa_head_dim": 128, "swa_v_head_dim": 128,
}

STUBS: list[str] = []


def _env_gate():
    """mkb/tools/env_gate.py loaded by path, so parsing the env imports nothing of vllm_torchtpu."""
    path = os.path.join(SRC, "vllm_torchtpu", "kernels", "experimental", "mkb", "tools", "env_gate.py")
    spec = importlib.util.spec_from_file_location("_mkb_env_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def served_env(text: str, extra=()) -> dict:
    gate = _env_gate()
    env = dict(RECIPE_DEFAULTS)
    env.update(gate.parse_env(text))
    env.update(gate.parse_env(" ".join(extra)))
    return env


def vllm_args(text: str, env: dict) -> dict:
    import re

    def arg(name, default):
        m = re.search(rf"--{name}[= ]+([^\s'\"]+)", text)
        return m.group(1) if m else default

    return dict(
        tp=int(env.get("TENSOR_PARALLEL_SIZE", "8") or 8),
        dp=int(env.get("DATA_PARALLEL_SIZE", "1") or 1),
        dcp=int(arg("decode-context-parallel-size", "1")),
        interleave=int(arg("cp-kv-cache-interleave-size", "128")),
        kv_dtype=env.get("KV_CACHE_DTYPE", "fp8") or "fp8",
        spec_k=int(env.get("DSPARK_NUM_SPECULATIVE_TOKENS", "7") or 7) if env.get("DSPARK", "") == "true" else 0,
        kv_offload=env.get("KV_OFFLOAD", "") == "true",
        max_model_len=int(env.get("MAX_MODEL_LEN", "262144") or 262144),
        ep=(env.get("ENABLE_EXPERT_PARALLEL", "true") or "true") == "true",
        # recipe: MAX_NUM_SEQS, else the largest client concurrency
        max_num_seqs=int(env.get("MAX_NUM_SEQS", "") or max(
            [int(c) for c in re.split(r"[,+ ]", env.get("CLIENT_CONCURRENCIES", "") or "") if c.isdigit()] or [256])),
        max_num_batched_tokens=int(env.get("MAX_NUM_BATCHED_TOKENS", "8192") or 8192),
    )


def write_model_dir(root: str, layers: int) -> tuple[str, str]:
    tc = json.loads(json.dumps(TEXT_CONFIG))
    tc["num_hidden_layers"] = layers
    tc["moe_layer_freq"] = tc["moe_layer_freq"][:layers]
    sac = tc["sparse_attention_config"]
    sac["sparse_attention_freq"] = sac["sparse_attention_freq"][:layers]
    sac["sparse_disable_index_value"] = sac["sparse_disable_index_value"][:layers]
    cfg = {"architectures": ["MiniMaxM3SparseForConditionalGeneration"], "model_type": "minimax_m3_vl",
           "text_config": tc, "torch_dtype": "bfloat16", "quantization_config": QUANT_CONFIG}
    model = os.path.join(root, "model")
    os.makedirs(os.path.join(model, "dspark"), exist_ok=True)
    with open(os.path.join(model, "config.json"), "w") as f:
        json.dump(cfg, f)
    dtc = json.loads(json.dumps(TEXT_CONFIG))
    dtc.update(json.loads(json.dumps(DSPARK_TEXT)))
    dq = json.loads(json.dumps(QUANT_CONFIG))
    dq["ignored_layers"] += [f"language_model.model.dspark.{m}" for m in (
        "confidence_head.proj", "fc", "markov_head.markov_w1", "markov_head.markov_w2")]
    dcfg = {"architectures": ["DSparkMiniMaxDraftModel"], "model_type": "minimax_m3_vl", "text_config": dtc,
            "torch_dtype": "bfloat16", "quantization_config": dq}
    with open(os.path.join(model, "dspark", "config.json"), "w") as f:
        json.dump(dcfg, f)
    return model, os.path.join(model, "dspark")


def aux_layers(vllm_config) -> tuple:
    """The aux hidden-state layers the DSpark drafter sets on the target (dflash.py: target_layer_ids + 1)."""
    from vllm_torchtpu.spec_decode.dflash import normalize_draft_config

    spec = vllm_config.speculative_config
    if spec is None:
        return ()
    ids = normalize_draft_config(spec.draft_model_config.hf_config).get("target_layer_ids", [])
    return tuple(int(i) + 1 for i in ids)


# ------------------------------------------------------------------------------------------------ stub 1: groups
class _FakeGroup:
    """A GroupCoordinator stand-in for one rank: sizes and rank order only; any collective raises."""

    def __init__(self, name: str, ranks, rank: int = 0):
        self.unique_name = name
        self.ranks = list(ranks)
        self.world_size = len(self.ranks)
        self.rank = rank
        self.rank_in_group = self.ranks.index(rank)
        self.local_rank = rank
        self.device_group = _FakePG(name, self.world_size, self.rank_in_group)
        self.cpu_group = self.device_group
        self.device_communicator = None
        self.use_device_communicator = False
        self.mq_broadcaster = None

    @property
    def is_first_rank(self):
        return self.rank_in_group == 0

    @property
    def is_last_rank(self):
        return self.rank_in_group == self.world_size - 1

    @property
    def first_rank(self):
        return self.ranks[0]

    @property
    def last_rank(self):
        return self.ranks[-1]

    # Traced collectives (--trace): vLLM's own custom ops (GroupCoordinator's use_custom_op_call form), whose
    # registered fakes give the shapes; the graph is never run.
    def all_reduce(self, x):
        import torch

        return x if self.world_size == 1 else torch.ops.vllm.all_reduce(x, group_name=self.unique_name)

    def all_gather(self, x, dim: int = -1):
        import torch

        if self.world_size == 1:
            return x
        return torch.ops.vllm.all_gather(x, dim % x.dim(), self.world_size, group_name=self.unique_name)

    def reduce_scatter(self, x, dim: int = -1):
        import torch

        if self.world_size == 1:
            return x
        return torch.ops.vllm.reduce_scatter(x, dim % x.dim(), self.world_size, group_name=self.unique_name)

    def __getattr__(self, name):
        raise RuntimeError(f"arm_fixture: _FakeGroup({self.unique_name}).{name} is not stubbed")


class _FakePG:
    """The process-group handle of a _FakeGroup; torch.distributed calls on it go to _collective (every rank holds
    this rank's values: the dummy weights are the same on every rank)."""

    def __init__(self, name, size, rank):
        self.name, self.size_, self.rank_ = name, size, rank

    def size(self):
        return self.size_

    def rank(self):
        return self.rank_


_PATCHED_DIST = False


def _patch_dist_collectives() -> None:
    global _PATCHED_DIST
    if _PATCHED_DIST:
        return
    import torch
    import torch.distributed as dist

    def wrap(name, fake):
        orig = getattr(dist, name)

        def call(*args, **kwargs):
            group = kwargs.get("group")
            if group is None:
                group = next((a for a in args if isinstance(a, _FakePG)), None)
            if isinstance(group, _FakePG):
                return fake(group, *args, **kwargs)
            return orig(*args, **kwargs)

        setattr(dist, name, call)

    def all_gather(g, out, t, group=None, async_op=False):
        for o in out:
            o.copy_(t)

    def all_gather_into_tensor(g, out, t, group=None, async_op=False):
        out.copy_(torch.cat([t.reshape(-1)] * g.size()).reshape(out.shape))

    def all_reduce(g, t, op=None, group=None, async_op=False):
        if op in (None, dist.ReduceOp.SUM):
            t.mul_(g.size())

    def all_gather_object(g, out, obj, group=None):
        for i in range(len(out)):
            out[i] = obj

    def broadcast(g, t, src=0, group=None, async_op=False):
        return None

    def barrier(g, group=None, async_op=False, device_ids=None):
        return None

    for name, fn in dict(all_gather=all_gather, all_gather_into_tensor=all_gather_into_tensor,
                         all_reduce=all_reduce, all_gather_object=all_gather_object, broadcast=broadcast,
                         barrier=barrier).items():
        wrap(name, fn)
    for name in ("get_rank", "get_world_size"):
        orig = getattr(dist, name)

        def call(group=None, _orig=orig, _name=name):
            if isinstance(group, _FakePG):
                return group.rank() if _name == "get_rank" else group.size()
            if group is None and not dist.is_initialized():
                return 0 if _name == "get_rank" else _WORLD_SIZE
            return _orig(group)

        setattr(dist, name, call)
    _PATCHED_DIST = True
    STUBS.append("torch.distributed collectives on the fake groups' handles: every rank contributes this rank's "
                 "tensor (all_gather copies, SUM all_reduce scales by the group size, broadcast / barrier no-ops); "
                 "dist.get_rank / get_world_size of the default world = 0 / world size")


_WORLD_SIZE = 1


def fake_groups(tp: int, dcp: int, ep: bool) -> None:
    from vllm.distributed import parallel_state as ps

    global _WORLD_SIZE
    _WORLD_SIZE = tp
    _patch_dist_collectives()

    world = list(range(tp))
    groups = dict(_WORLD=world, _INNER_DP_WORLD=world, _TP=world, _DCP=list(range(dcp)), _PP=[0], _DP=[0],
                  _EP=world if ep else [0], _EPLB=world if ep else [0], _PCP=[0], _ETP=[0])
    for attr, ranks in groups.items():
        if hasattr(ps, attr):
            setattr(ps, attr, _FakeGroup(attr.strip("_").lower(), ranks))
    if hasattr(ps, "_NODE_COUNT"):
        ps._NODE_COUNT = 1
    STUBS.append(f"parallel groups: rank 0, TP {tp}, DCP {dcp} [0..{dcp - 1}], EP {tp if ep else 1}")


# ------------------------------------------------------------------------------------------ stub 2: pallas AR
def fake_pallas_all_reduce(tp: int) -> None:
    import jax
    import torch

    from vllm_torchtpu.distributed import pallas_all_reduce as par

    mesh = jax.make_mesh((tp,), ("x",), devices=jax.devices()[:tp])
    fields = {f for f in par._Armed.__dataclass_fields__}
    kw = dict(ranks=tuple(range(tp)), op=None, rank=torch.zeros((1, 1), dtype=torch.int32), rank_ordered=True,
              mesh=mesh)
    if "max_bytes" in fields:
        import vllm_torchtpu.envs as envs

        kw["max_bytes"] = int(envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES)
    if "mesh_index" in fields:
        kw["mesh_index"] = 0
    par._ARMED = par._Armed(**{k: v for k, v in kw.items() if k in fields})
    STUBS.append("pallas_all_reduce._ARMED: rank-ordered record over a ('x',) mesh of 8 CPU devices")


# ------------------------------------------------------------------------------------- stub 3: device type
def fake_tpu_device_type() -> None:
    """torch_tpu names PrivateUse1 "tpu" only when it sees TPU hardware; vLLM's DeviceConfig (TpuPlatform
    device_type) parses torch.device("tpu"). Name the backend so the config builds; the model loads on CPU
    (device_config.device = cpu), and any tensor really placed on "tpu" still fails."""
    import torch

    try:
        torch.device("tpu")
        return
    except RuntimeError:
        pass
    torch.utils.rename_privateuse1_backend("tpu")
    # the loader's gc step asks the (now "tpu", allocator-less) accelerator to empty its cache
    torch.accelerator.empty_cache = lambda: None
    STUBS.append('torch PrivateUse1 renamed "tpu" (no TPU runtime; the model is built on CPU); '
                 'torch.accelerator.empty_cache no-op')


# ------------------------------------------------------------------------------- stub 4: jax_op on CPU tensors
JAX_OP_CALLS: dict[str, int] = {}


def fake_jax_op_cpu_calls() -> None:
    """A torch_tpu jax_op called eagerly with CPU tensors (load-time weight transforms, e.g. the fp4 requant) runs
    its registered fake kernel instead (torch_tpu's default fake exports the JAX function, so signature / shape
    errors still raise) and returns zero-filled outputs of the fake's shapes and dtypes. Ops called with real
    "tpu" tensors are untouched (there are none here)."""
    import torch
    from torch_tpu._internal.pallas import pallas

    orig = pallas._JaxCustomOpDef.__call__

    def call(self, *args, **kwargs):
        ts = [t for a in (*args, *kwargs.values()) for t in (a if isinstance(a, (list, tuple)) else (a,))
              if isinstance(t, torch.Tensor)]
        if (torch.compiler.is_compiling() or not ts or any(t.device.type != "cpu" for t in ts)
                or self._abstract_fn is None):
            return orig(self, *args, **kwargs)
        norm_args = tuple(pallas._normalize_caller_arg(a) for a in args)
        norm_kwargs = {k: pallas._normalize_caller_arg(v) for k, v in kwargs.items()}
        out = self._abstract_fn(*norm_args, **norm_kwargs)
        name = getattr(self, "_qualname", None) or getattr(self, "_name", "?")
        JAX_OP_CALLS[name] = JAX_OP_CALLS.get(name, 0) + 1
        return _zeros_like_tree(out)

    pallas._JaxCustomOpDef.__call__ = call
    STUBS.append("jax_op eager calls on CPU tensors -> the op's fake kernel, zero-filled outputs (shape-only)")


def _zeros_like_tree(x):
    import torch

    if isinstance(x, torch.Tensor):
        if x.device.type not in ("cpu", "meta"):
            return x
        out = torch.empty(x.shape, dtype=x.dtype, device="cpu")
        if out.numel():
            out.view(torch.uint8).zero_() if out.element_size() == 1 else out.zero_()  # fp4 x2 / fp8: bytes
        return out
    if isinstance(x, (list, tuple)):
        return type(x)(_zeros_like_tree(v) for v in x)
    return x


# ------------------------------------------------------------------------------------------------ config
def build_vllm_config(model_dir: str, draft_dir: str, a: dict):
    from vllm.engine.arg_utils import EngineArgs

    kw = dict(model=model_dir, tensor_parallel_size=a["tp"], data_parallel_size=a["dp"],
              decode_context_parallel_size=a["dcp"], cp_kv_cache_interleave_size=a["interleave"],
              enable_expert_parallel=a["ep"], kv_cache_dtype=a["kv_dtype"], block_size=128,
              max_model_len=a["max_model_len"], skip_tokenizer_init=True, trust_remote_code=True,
              load_format="dummy", max_num_seqs=a["max_num_seqs"],
              max_num_batched_tokens=a["max_num_batched_tokens"], enforce_eager=True,
              language_model_only=True)
    if a["spec_k"]:
        kw["speculative_config"] = {"method": "dspark", "model": draft_dir, "num_speculative_tokens": a["spec_k"]}
    if a["kv_offload"]:
        kw["kv_transfer_config"] = {"kv_connector": "TPURaidenOffloadingConnector",
                                    "kv_connector_module_path": "vllm_torchtpu.offload.raiden_connector",
                                    "kv_role": "kv_both", "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 30}}
    return EngineArgs(**kw).create_engine_config()


# ------------------------------------------------------------------------------------------------ main
def run(text: str, extra=(), layers: int = 12, trace: bool = False, aot: bool = True, blocks: int = 512,
        tpu_aot: bool = False, aot_buckets=None) -> int:
    env = served_env(text, extra)
    a = vllm_args(text, env)
    os.environ.update({k: v for k, v in env.items()})
    os.environ["JAX_PLATFORMS"] = "cpu"
    # TpuPlatform asks torch_tpu's PCI scan for the slice topology unless this is set (the served host: 2x2x1)
    os.environ.setdefault("TORCH_TPU_TOPOLOGY", "2x2x1")
    os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={a['tp']}")
    if f"device_count={a['tp']}" not in os.environ["XLA_FLAGS"]:
        os.environ["XLA_FLAGS"] += f" --xla_force_host_platform_device_count={a['tp']}"
    print(f"[arm_fixture] {len(env)} env items; vLLM args {a}; {layers} layers", flush=True)
    if tpu_aot:
        # the served LIBTPU_INIT_ARGS (recipe default + the dry file's LIBTPU_EXTRA_ARGS), before libtpu loads
        os.environ["LIBTPU_INIT_ARGS"] = served_libtpu_args(text, env, a)
        if os.environ.get("ARM_FIXTURE_LIBTPU_EXTRA"):  # e.g. LLO dumps (--xla_jf_dump_to=... --xla_jf_dump_llo_text)
            os.environ["LIBTPU_INIT_ARGS"] += " " + os.environ["ARM_FIXTURE_LIBTPU_EXTRA"]
        os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] = "1"
        print(f"[arm_fixture] aot: LIBTPU_INIT_ARGS={os.environ['LIBTPU_INIT_ARGS']}", flush=True)
        install_op_recorders()

    fake_tpu_device_type()
    fake_jax_op_cpu_calls()

    tmp = tempfile.mkdtemp(prefix="arm_fixture_")
    model_dir, draft_dir = write_model_dir(tmp, layers)
    t0 = time.perf_counter()
    stage = "config"
    try:
        vllm_config = build_vllm_config(model_dir, draft_dir, a)
        stage = "groups"
        fake_groups(a["tp"], a["dcp"], a["ep"])
        stage = "load_model"
        model = load_model(vllm_config)
        stage = "arm"
        n = arm(model, vllm_config, a)
    except Exception:
        print(f"[arm_fixture] FAILED at stage {stage} after {time.perf_counter() - t0:.1f} s", flush=True)
        traceback.print_exc()
        print("[arm_fixture] stubs: " + "; ".join(STUBS))
        return 1
    print(f"[arm_fixture] jax_op CPU calls (shape-only): {JAX_OP_CALLS}")
    print(f"[arm_fixture] ARM OK: {n} MKB layers, {time.perf_counter() - t0:.1f} s; stubs: " + "; ".join(STUBS))
    if not trace and not tpu_aot:
        return 0
    rc = 0
    if trace:
        rc = _run_trace(model, vllm_config, a, aot, blocks)
    if tpu_aot:
        t2 = time.perf_counter()
        try:
            bad = aot_stage(model, vllm_config, a, blocks, aot_buckets)
        except Exception:
            print(f"[arm_fixture] AOT FAILED (stage error) after {time.perf_counter() - t2:.1f} s", flush=True)
            traceback.print_exc()
            return 1
        print(f"[arm_fixture] AOT {'FAILED' if bad else 'OK'}: {len(AOT_RESULTS)} (op, T) compiles, {bad} failed, "
              f"{time.perf_counter() - t2:.1f} s", flush=True)
        rc = rc or (1 if bad else 0)
    return rc


def _run_trace(model, vllm_config, a, aot, blocks) -> int:
    t1 = time.perf_counter()
    try:
        done = trace_stage(model, vllm_config, a, aot=aot, blocks=blocks)
    except Exception:
        print(f"[arm_fixture] TRACE FAILED after {time.perf_counter() - t1:.1f} s (buckets traced OK: {TRACED})",
              flush=True)
        traceback.print_exc(limit=2)
        return 1
    print(f"[arm_fixture] TRACE OK: buckets {done} ({'aot_eager' if aot else 'eager'}, fullgraph, dim 0 dynamic), "
          f"{time.perf_counter() - t1:.1f} s")
    return 0


# ------------------------------------------------------------------------------------------- --trace stage
TRACED: list[int] = []
FAILED: list = []


def _user_frame(e: BaseException) -> str:
    """The innermost src/ frame of the error's user stack (Dynamo's "User stack" / "from user code" text)."""
    import re

    text = str(e)
    hits = re.findall(r'File "([^"]+/src/vllm_torchtpu/[^"]+)", line (\d+), in (\w+)', text)
    if not hits:
        return "?"
    f, line, fn = hits[-1]
    return f"{f.split('/src/')[-1]}:{line} ({fn})"


class _Traced(Exception):
    """Raised by the trace backend's compiled callable: Dynamo finished the trace and its guards (the dim-0
    constraint check included) and is about to run the graph, which the fixture does not (no TPU kernels)."""


def bind_kv_stacks(vllm_config, blocks: int) -> dict:
    """The KV cache manager's binding at `blocks` pages: every MiniMax-M3 cache module of the static forward
    context with a kv_stack tag goes into allocate_layer_kv_stacks (others get a per-layer zeros cache), then
    tpu_bind_kv_cache binds them by layer name, as KVCacheManager.initialize_kv_cache does."""
    import torch

    from vllm_torchtpu.models.minimax_m3.attention import MiniMaxM3Cache
    from vllm_torchtpu.runner.kv_cache_manager import allocate_layer_kv_stacks
    from vllm_torchtpu.utils import tpu_bind_kv_cache

    ctx = vllm_config.compilation_config.static_forward_context
    entries, caches = {}, {}
    for i, (name, mod) in enumerate(ctx.items()):
        if not isinstance(mod, MiniMaxM3Cache):
            continue
        spec = mod.get_kv_cache_spec(vllm_config)
        shape = mod.kv_cache_shape(blocks)
        if shape is None:
            shape = (blocks, spec.block_size, spec.num_kv_heads, spec.head_size)
        if mod.kv_stack is not None:
            kind, row, share = mod.kv_stack
            entries[name] = (kind, row, share, tuple(shape), spec.dtype, (i, 0))
        else:
            caches[name] = torch.zeros(shape, dtype=spec.dtype, device="meta")
    if entries:
        caches.update(allocate_layer_kv_stacks(entries, "meta"))  # no storage: served page counts are free
    tpu_bind_kv_cache(caches, ctx, [])
    return caches


class FakeTpu:
    """Stub 6 (--trace only): the traced program sees "tpu" tensors, as on the server: model code dispatches on
    tensor.device.type == "tpu" (Pallas kernels vs CPU reference paths, e.g. moe_redundant.remap_ids). After arm,
    every torch tensor reachable from the model (parameters, buffers, plain / container module attributes, the
    plan), the bound KV caches and the module-level tensor holders of vllm_torchtpu (mkb_layout / norm_hoist
    stacks, ...) is replaced by a FakeTensor of the same shape / dtype / strides on device "tpu" (no storage);
    tensors that alias stay aliased. The step inputs are built as fake "tpu" tensors too."""

    def __init__(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        self.mode = FakeTensorMode(allow_non_fake_inputs=True)
        self.memo: dict = {}
        self.seen: set = set()
        self.count = 0

    def tensor(self, t):
        import torch

        from torch._subclasses.fake_tensor import FakeTensor

        if isinstance(t, FakeTensor):
            return t
        got = self.memo.get(id(t))
        if got is not None:
            return got[1]
        with self.mode:
            f = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=t.dtype, device="tpu")
        if isinstance(t, torch.nn.Parameter):
            f = torch.nn.Parameter(f, requires_grad=False)
        self.memo[id(t)] = (t, f)  # keep t alive: ids stay unique
        self.count += 1
        return f

    def walk(self, x, depth: int = 0):
        """x with every reachable torch tensor faked (containers rebuilt, objects / modules updated in place)."""
        import dataclasses

        import torch

        if isinstance(x, torch.Tensor):
            return self.tensor(x)
        if isinstance(x, torch.nn.Module):
            # a module restarts the depth budget (`seen` stops cycles): modules reached through links (Kernel A qkvn:
            # layer -> next layer -> ...) sit deeper than any container nesting
            depth = 0
        if depth > 8 or isinstance(x, (str, bytes, int, float, bool, type(None), type)) or callable(x) and \
                not isinstance(x, torch.nn.Module):
            return x
        if isinstance(x, (list, tuple)):
            out = [self.walk(v, depth + 1) for v in x]
            if all(o is v for o, v in zip(out, x)):
                return x
            return type(x)(out) if not hasattr(x, "_fields") else type(x)(*out)
        if isinstance(x, dict):
            for k in list(x):
                v = x[k]
                n = self.walk(v, depth + 1)
                if n is not v:
                    x[k] = n
            return x
        if id(x) in self.seen:
            return x
        self.seen.add(id(x))
        if isinstance(x, torch.nn.Module):
            for d in (x._parameters, x._buffers):
                for k, v in list(d.items()):
                    if v is not None:
                        d[k] = self.tensor(v)
            for k, v in list(vars(x).items()):
                if k in ("_parameters", "_buffers", "_modules"):
                    continue
                n = self.walk(v, depth + 1)
                if n is not v:
                    x.__dict__[k] = n
            for m in x._modules.values():
                if m is not None:
                    self.walk(m, depth + 1)
            return x
        if dataclasses.is_dataclass(x) or hasattr(x, "__dict__") and type(x).__module__.startswith(
                ("vllm_torchtpu", "vllm.")):
            for k, v in list(getattr(x, "__dict__", {}).items()):
                n = self.walk(v, depth + 1)
                if n is not v:
                    try:
                        object.__setattr__(x, k, n)
                    except (AttributeError, TypeError):
                        pass
        return x

    def globals_(self) -> None:
        """Module-level tensors / tensor containers of vllm_torchtpu (stacks, tables, cached index tensors)."""
        import torch

        for name, mod in list(sys.modules.items()):
            if not name.startswith("vllm_torchtpu") or mod is None:
                continue
            for k, v in list(vars(mod).items()):
                if isinstance(v, torch.Tensor) or isinstance(v, (dict, list)) and _holds_tensor(v):
                    n = self.walk(v)
                    if n is not v:
                        setattr(mod, k, n)


def _holds_tensor(x, depth: int = 0) -> bool:
    import torch

    if isinstance(x, torch.Tensor):
        return True
    if depth > 3:
        return False
    if isinstance(x, dict):
        return any(_holds_tensor(v, depth + 1) for v in x.values())
    if isinstance(x, (list, tuple)):
        return any(_holds_tensor(v, depth + 1) for v in x)
    return False


def served_blocks_per_req(vllm_config) -> int:
    """Block-table width per request: the MiniMax-M3 cache spec's max_num_blocks_per_req at max_model_len (vLLM's
    worker block table; the MLA spec is DCP-sharded: cdiv(max_model_len, block_size * dcp))."""
    from vllm.utils.math_utils import cdiv

    from vllm_torchtpu.models.minimax_m3.attention import MiniMaxM3Cache

    ctx = vllm_config.compilation_config.static_forward_context
    mod = next((m for m in ctx.values() if isinstance(m, MiniMaxM3Cache)), None)
    if mod is None:
        return cdiv(vllm_config.model_config.max_model_len, vllm_config.cache_config.block_size)
    return int(mod.get_kv_cache_spec(vllm_config).max_num_blocks_per_req(
        vllm_config, vllm_config.model_config.max_model_len))


def decode_metadata(vllm_config, a: dict, num_tokens: int, fake=None) -> tuple:
    """tpu_runner._dummy_run's warmup batch (pre-KV-init AttentionMetadata form): input ids / positions of
    `num_tokens` zeros, one token per request for min(T, num_reqs) requests, pure-decode request_distribution,
    seq_lens 1, a zero block table of num_reqs x blocks-per-request; num_reqs as the runner's
    num_reqs_max_model_len (SMEM page budget, max_num_reqs, max_num_tokens)."""
    import torch

    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend, page_table_entry_bytes
    from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
    from vllm_torchtpu.runner.utils import MIN_NUM_SEQS

    pads = token_paddings(vllm_config)
    blocks_per_req = served_blocks_per_req(vllm_config)
    num_reqs = min(PallasAttentionBackend.get_max_num_seqs_for_pages(blocks_per_req,
                                                                     page_table_entry_bytes(vllm_config)),
                   max(a["max_num_seqs"], MIN_NUM_SEQS), pads[-1])
    actual = min(num_tokens, num_reqs)
    input_ids = torch.zeros(num_tokens, dtype=torch.int32)
    positions = torch.zeros(num_tokens, dtype=torch.int32)
    qsl = torch.cumsum(torch.tensor([0] + [1] * actual + [0] * (num_reqs - actual), dtype=torch.int32), 0,
                       dtype=torch.int32)
    md = AttentionMetadata(input_positions=positions,
                           block_tables=torch.zeros(num_reqs * blocks_per_req, dtype=torch.int32),
                           seq_lens=torch.ones(num_reqs, dtype=torch.int32), query_start_loc=qsl,
                           request_distribution=torch.tensor([actual] * 3, dtype=torch.int32))
    if fake is not None:
        input_ids, positions = fake.tensor(input_ids), fake.tensor(positions)
        md = AttentionMetadata(input_positions=positions, block_tables=fake.tensor(md.block_tables),
                               seq_lens=fake.tensor(md.seq_lens), query_start_loc=fake.tensor(md.query_start_loc),
                               request_distribution=fake.tensor(md.request_distribution))
    return input_ids, positions, md, num_reqs


def tpu_load_prebuilds(vllm_config) -> None:
    """The jax_op registrations a TPU load makes eagerly and the CPU load skips (gated on the weights' device being
    "tpu", or done by runner pieces the fixture does not run): moe_redundant's assign / moves ops (its
    process-weights hook: `if device.type == "tpu"`), tpu_runner._initialize_quantization_kernels (the quantized
    matmul ops). Dynamo cannot trace a registration, so the trace needs them built first, as on TPU."""
    from vllm.config import set_current_vllm_config

    from vllm_torchtpu.layers.adapter import moe_redundant
    from vllm_torchtpu.layers.adapter.linear_common import _get_quantized_matmul_fp4_op, _get_quantized_matmul_op

    if moe_redundant.ENABLED:
        moe_redundant._get_assign_op()
        if moe_redundant.FAST:
            moe_redundant._get_assign_fast_op()
        if moe_redundant.MOVES:
            moe_redundant._get_moves_op()
    with set_current_vllm_config(vllm_config):
        _get_quantized_matmul_op()
        _get_quantized_matmul_fp4_op()


def trace_buckets(pads) -> list:
    """The served decode buckets in the MKB window (applies' open interval) plus the bucket below and above."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    lo, hi = mb.mkb_range_window(paddings=pads)
    inside = [p for p in pads if lo < p < hi]
    below = [p for p in pads if p <= lo][-1:]
    above = [p for p in pads if p >= hi][:1]
    return below + inside + above


_SETUP: dict = {}


def _trace_setup(model, vllm_config, blocks: int):
    """Once per process (trace and aot share it): prebuilds, KV stacks, fake "tpu" tensors."""
    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    if _SETUP:
        return _SETUP["fake"], _SETUP["caches"], _SETUP["pads"]
    tpu_load_prebuilds(vllm_config)
    caches = bind_kv_stacks(vllm_config, blocks)
    if os.environ.get("ARM_FIXTURE_ANCHOR") == "1" and mb.plan_of(model.model) is not None:
        # the served runner builds the MKB anchor ops after the KV caches are bound (kv_cache_manager): every trace
        # then reads the anchored tensors first (placeholder order as served)
        mb.prebuild_anchor(model.model)
    pads = token_paddings(vllm_config)
    if tuple(mb.PADDINGS["p"]) != tuple(pads):
        raise RuntimeError(f"mkb_backbone.PADDINGS {mb.PADDINGS['p']} != the runner paddings {pads} "
                           "(arm_route_large records them)")
    fake = FakeTpu()
    fake.walk(model)
    fake.walk(vllm_config.compilation_config.static_forward_context)
    fake.globals_()
    # mkb_ws._R3 maps id(served small stack) -> its [R, 1, N] copy: re-key it by the fakes' ids (the walk faked keys'
    # tensors and values, not the int keys), as the served process keys it by its own tensors
    from vllm_torchtpu.models.minimax_m3 import mkb_ws

    mkb_ws._R3.update({id(fake.memo[k][1]): fake.tensor(v) for k, v in list(mkb_ws._R3.items()) if k in fake.memo})
    STUBS.append(f"--trace/--aot: {fake.count} tensors (model, plan, KV caches, vllm_torchtpu module-level holders) "
                 "replaced by fake 'tpu' tensors; traced collectives = vLLM's custom ops (fakes)")
    caches = {k: fake.tensor(v) for k, v in caches.items()}
    _SETUP.update(fake=fake, caches=caches, pads=pads)
    return fake, caches, pads


def trace_stage(model, vllm_config, a: dict, aot: bool = True, blocks: int = 512, buckets=None, capture=None,
                raise_on_fail: bool = True) -> list:
    """For each bucket: torch.compile(fullgraph=True, dynamic=False) of MiniMaxM3Model.forward with input_ids /
    positions dim 0 marked dynamic (vLLM _mark_dynamic_inputs; backed_size_oblivious when compile_sizes has 1,
    as TpuPlatform switches it), under the step's forward context. The backend runs AOTAutograd over the graph
    (fake tensors: every jax_op's registered fake runs) and returns a callable that raises _Traced, so a bucket
    passes once Dynamo produced its graph and guards (a pinned dynamic dim raises ConstraintViolationError)."""
    import contextlib

    import torch
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3Model

    inner = model.model
    fake, caches, pads = _trace_setup(model, vllm_config, blocks)
    if buckets is None and os.environ.get("ARM_FIXTURE_TRACE_BUCKETS"):  # e.g. "16,96,192,4096,8192" (prefill too)
        buckets = [int(x) for x in os.environ["ARM_FIXTURE_TRACE_BUCKETS"].split(",") if x.strip()]
    buckets = trace_buckets(pads) if buckets is None else list(buckets)
    # ARM_FIXTURE_PLACEHOLDERS=1: every trace's piecewise subgraph 0 (split at vLLM's splitting ops) must take the
    # same inputs in the same order (shape_variants hands a compile range's executable between traces)
    ph_check = os.environ.get("ARM_FIXTURE_PLACEHOLDERS") == "1"
    sub0 = {}
    shapes = {k.split("attn")[-1] or "kv": list(v.shape) for k, v in caches.items() if ".layers.0." in k}
    print(f"[arm_fixture] trace: paddings {pads}; buckets {buckets}; KV {len(caches)} caches bound, layer 0 "
          f"{shapes}; block table {served_blocks_per_req(vllm_config)} pages / request", flush=True)
    sizes = vllm_config.compilation_config.compile_sizes or []
    fx_patch = (torch.fx.experimental._config.patch(backed_size_oblivious=True) if 1 in sizes
                else contextlib.nullcontext())
    graphs = {}

    def backend(gm, example_inputs):
        graphs["gm"] = gm
        if ph_check:
            from vllm.compilation.backends import split_graph

            from vllm_torchtpu.compilation import shape_variants
            ops = list(vllm_config.compilation_config.splitting_ops or [])
            _, items = split_graph(gm, ops)
            subs = [it.graph for it in items if not it.is_splitting_graph]
            sub0[graphs["t"]] = [(tuple(shape_variants.placeholder_entries(m)),
                                  tuple(n.name for n in m.graph.nodes if n.op == "placeholder")) for m in subs]
        if capture is not None:
            capture_pallas_calls(gm, graphs["t"], capture)
        if aot:
            from torch._dynamo.backends.debugging import aot_eager

            aot_eager(gm, example_inputs)  # AOTAutograd over fake tensors (custom ops' fakes)

        def run(*args):
            raise _Traced()

        return run

    def fwd(input_ids, positions):
        return MiniMaxM3Model.forward(inner, input_ids, positions)

    for t in buckets:
        torch._dynamo.reset()
        input_ids, positions, md, num_reqs = decode_metadata(vllm_config, a, t, fake)
        per_layer = {name: md for name in caches}
        torch._dynamo.mark_dynamic(input_ids, 0)
        torch._dynamo.mark_dynamic(positions, 0)
        ws = mb.ws_step(mb.plan_of(inner), t) if mb.plan_of(inner) is not None else False
        compiled = torch.compile(fwd, fullgraph=True, dynamic=False, backend=backend)
        graphs["t"] = t
        t0 = time.perf_counter()
        try:
            with set_current_vllm_config(vllm_config), set_forward_context(per_layer, vllm_config, num_tokens=0), \
                    fx_patch:
                try:
                    compiled(input_ids, positions)
                    raise RuntimeError(f"arm_fixture: T{t} ran without the trace backend (no graph compiled?)")
                except _Traced:
                    pass
        except Exception as e:  # report every bucket; the first one's traceback in full
            where = _user_frame(e)
            FAILED.append((t, f"{type(e).__name__}: {str(e).splitlines()[0][:200]}", where))
            print(f"[arm_fixture] trace T{t} FAILED ({num_reqs} reqs, ws step {ws}): {FAILED[-1][1]} at {where}",
                  flush=True)
            if len(FAILED) == 1:
                traceback.print_exc()
            continue
        n_ops = sum(1 for nd in graphs["gm"].graph.nodes if nd.op == "call_function")
        mkb_ops = sorted({str(nd.target).split(".")[1] for nd in graphs["gm"].graph.nodes
                          if nd.op == "call_function" and "mkb" in str(nd.target)})
        # graph inputs (shape_variants hands a bucket's executable over only between traces of equal input lists)
        ph = [nd for nd in graphs["gm"].graph.nodes if nd.op == "placeholder"]
        sym = [nd.name for nd in ph
               if isinstance(nd.meta.get("example_value", nd.meta.get("val")), (torch.SymInt, int))]
        print(f"[arm_fixture] trace T{t} OK ({num_reqs} reqs, ws step {ws}): {n_ops} graph ops, MKB ops "
              f"{mkb_ops}, {time.perf_counter() - t0:.1f} s; {len(ph)} graph inputs, scalar inputs {sym}",
              flush=True)
        TRACED.append(t)
    if ph_check and sub0:
        from vllm_torchtpu.compilation import shape_variants
        ts = sorted(sub0)
        for t in ts:
            print(f"[arm_fixture] placeholders T{t}: {len(sub0[t])} subgraphs, subgraph 0 {len(sub0[t][0][0])} inputs",
                  flush=True)
        bad = 0
        for i, t1 in enumerate(ts):
            for t2 in ts[i + 1:]:
                (e1, n1), (e2, n2) = sub0[t1][0], sub0[t2][0]
                if e1 != e2:
                    bad += 1
                    k = next((j for j, (x, y) in enumerate(zip(e1, e2)) if x != y), min(len(e1), len(e2)))
                    print(f"[arm_fixture] PLACEHOLDER MISMATCH subgraph 0 T{t1} vs T{t2}: "
                          f"{shape_variants.first_difference(e1, e2)} [{n1[k] if k < len(n1) else '-'} vs "
                          f"{n2[k] if k < len(n2) else '-'}]", flush=True)
        print(f"[arm_fixture] PLACEHOLDERS {'OK' if not bad else 'MISMATCH'} over T {ts}", flush=True)
    if FAILED and raise_on_fail:
        raise RuntimeError(f"trace failed at buckets {[f[0] for f in FAILED]}: " +
                           "; ".join(f"T{t}: {m} at {w}" for t, m, w in FAILED))
    return buckets


# --------------------------------------------------------------------------------------------- --aot stage
SHARD_MAPS: dict = {}   # id(sharded fn) -> (body, mesh, in_specs, out_specs)
JAX_OP_FNS: dict = {}   # jax_op name -> the fn handed to pallas.jax_op
AOT_RESULTS: list = []


def served_libtpu_args(text: str, env: dict, a: dict) -> str:
    """The server's LIBTPU_INIT_ARGS: the recipe's DEFAULT_LIBTPU_INIT_ARGS (c48c64.jsonnet libtpuScript, from the
    served env) + ' ' + the dry file's LIBTPU_EXTRA_ARGS verbatim (or the dry file's LIBTPU_INIT_ARGS override)."""
    import re

    m = re.search(r"'LIBTPU_INIT_ARGS=([^']*)'", text) or re.search(r"\bLIBTPU_INIT_ARGS=(\S+)", text)
    if m:
        return m.group(1)
    sp = (env.get("TPU_MOE_SEQUENCE_PARALLEL", "0") or "0") == "1"
    out = (" --xla_tpu_use_minor_sharding_for_major_trivial_input=true "
           f"--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter={'true' if sp else 'false'} "
           "--xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_tpu_enable_async_collective_merger=false")
    har = int(env.get("TPU_TP_HIERARCHICAL_ALL_REDUCE_MIN_TOKENS", "0") or 0)
    if a["tp"] > 1 and har > 0:
        out += (" --xla_tpu_enable_sparse_core_hierarchical_all_reduce=true "
                f"--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes={har * TEXT_CONFIG['hidden_size'] * 2}")
    if env.get("TPU_MOE_FUSED_EP_ASYNC_ROW_GATHER", "0") == "1" or env.get("TPU_ATTN_MOE_OVERLAP", "0") == "1":
        out += (" --xla_enable_async_all_gather=true --xla_tpu_enable_sparse_core_collective_offload_all_gather=true "
                "--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=262144")
    m = re.search(r"'LIBTPU_EXTRA_ARGS=([^']*)'", text) or re.search(r"\bLIBTPU_EXTRA_ARGS=(\S+)", text)
    if m and m.group(1):
        out += " " + m.group(1)
    return out


def install_op_recorders() -> None:
    """Record (not change) every jax.shard_map and pallas.jax_op the arm builds, so --aot can rebuild an op's
    shard_map body over the TPU topology mesh."""
    import jax
    from torch_tpu._internal.pallas import pallas

    orig_sm = jax.shard_map

    def shard_map(f=None, /, **kw):
        if f is None:
            return lambda g: shard_map(g, **kw)
        out = orig_sm(f, **kw)
        SHARD_MAPS[id(out)] = (f, kw.get("mesh"), kw.get("in_specs"), kw.get("out_specs"), out)
        return out

    jax.shard_map = shard_map
    orig_op = pallas.jax_op

    def jax_op(name, fn=None, /, **kw):
        if fn is None:
            return lambda g: jax_op(name, g, **kw)
        JAX_OP_FNS[name] = fn
        return orig_op(name, fn, **kw)

    pallas.jax_op = jax_op
    import torch_tpu._internal.pallas as pal_pkg

    if getattr(pal_pkg, "jax_op", None) is orig_op:
        pal_pkg.jax_op = jax_op


def _shard_record(fn, depth: int = 0):
    """The shard_map record behind a jax_op fn (directly, via mkb_backbone._annotated's `body`, or a closure)."""
    if fn is None or depth > 3:
        return None
    rec = SHARD_MAPS.get(id(fn))
    if rec is not None:
        return rec
    g = getattr(fn, "__globals__", {})
    if "body" in g and g["body"] is not fn:
        rec = _shard_record(g["body"], depth + 1)
        if rec is not None:
            return rec
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            rec = _shard_record(cell.cell_contents, depth + 1)
        except ValueError:
            continue
        if rec is not None:
            return rec
    return _shard_record(getattr(fn, "__wrapped__", None), depth + 1)


def capture_pallas_calls(gm, t: int, capture: dict) -> None:
    """(op name, T) -> the per-rank operands (shape, dtype) of every pallas custom-op call in the traced graph,
    T-dependent dims at the trace's bucket (the symbol's hint)."""
    import torch

    def spec(v):
        if isinstance(v, torch.fx.Node):
            v = v.meta.get("example_value", v.meta.get("val"))
        if isinstance(v, torch.Tensor):
            shape = tuple(int(d.node.hint) if isinstance(d, torch.SymInt) else int(d) for d in v.shape)
            return ("T", shape, v.dtype)
        if isinstance(v, (list, tuple)):
            return ("L", tuple(spec(x) for x in v))
        if isinstance(v, torch.SymInt):
            return ("C", int(v.node.hint))
        return ("C", v)

    for nd in gm.graph.nodes:
        if nd.op != "call_function" or not isinstance(nd.target, torch._ops.OpOverload):
            continue
        name = nd.target._schema.name
        if not name.startswith("pallas::"):
            continue
        capture.setdefault((name, t), tuple(spec(x) for x in nd.args))


def _jax_dtype_shape(shape, dt):
    import jax.numpy as jnp
    import torch

    if dt == getattr(torch, "float4_e2m1fn_x2", None):
        return (*shape[:-1], shape[-1] * 2), jnp.float4_e2m1fn
    return shape, jnp.dtype(str(dt).replace("torch.", ""))


def _tpu_topology(n: int):
    import numpy as np
    from jax.experimental import topologies

    topo = topologies.get_topology_desc(os.environ.get("ARM_FIXTURE_TOPOLOGY", "tpu7x:2x2x1"), "tpu")
    return np.array(topo.devices[:n])


def aot_select(name: str) -> bool:
    """The decode-serving MKB / Kernel A ops: the MKB prologue / layer / WS / C32_EP ops and mega_moe; with
    ARM_FIXTURE_AOT_MSA=1 also the served MSA DCP jax_ops (score / write per rank, head-parallel / attend+merge
    SPMD ops): the KV_STACK shape proof of the non-MK attention path."""
    if os.environ.get("ARM_FIXTURE_AOT_MSA", "") == "1" and "minimax_m3_msa_dcp" in name:
        return True
    return "minimax_m3_mkb" in name or "minimax_m3_mega_moe" in name


def aot_stage(model, vllm_config, a: dict, blocks: int, buckets=None) -> int:
    """Deviceless TPU compile (tpu7x:2x2x1) of every MKB / Kernel A op the served decode forward calls, at each
    decode bucket <= 128 and each WS bucket, with the operands the traced forward passes (shapes / dtypes from the
    Dynamo graph's fake tensors), under the served LIBTPU_INIT_ARGS (set before libtpu loaded) and the served env.
    Each op is its recorded shard_map body rebuilt over the TPU devices with the op's own partition specs."""
    import jax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding

    from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb

    try:
        pltpu.get_tpu_info()
    except Exception:  # no TPU runtime here: the served chip's info (VMEM / SMEM capacities) for trace-time reads
        pltpu.get_tpu_info = lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
        STUBS.append("--aot: pltpu.get_tpu_info = tpu7x chip info (no TPU runtime on the VM)")
    pads = token_paddings(vllm_config)
    ws = list(mb.ws_buckets()) if mb.mode() == "ws" else []
    if buckets is None:
        buckets = sorted({p for p in pads if p <= 128} | set(ws))
    capture: dict = {}
    trace_stage(model, vllm_config, a, aot=False, blocks=blocks, buckets=buckets, capture=capture,
                raise_on_fail=False)
    devices = _tpu_topology(a["tp"])
    todo = sorted(((n, t), args) for (n, t), args in capture.items() if aot_select(n))
    print(f"[arm_fixture] aot: buckets {buckets}; {len(todo)} (op, T) calls of {len({n for (n, _), _ in todo})} "
          f"MKB / Kernel A ops; KV pages {blocks}, block table {served_blocks_per_req(vllm_config)} / request; "
          f"topology {os.environ.get('ARM_FIXTURE_TOPOLOGY', 'tpu7x:2x2x1')}", flush=True)
    bad = 0
    for (name, t), args in todo:
        short = name.split("::")[-1]
        t0 = time.perf_counter()
        rec = _shard_record(JAX_OP_FNS.get(name))
        if rec is None and JAX_OP_FNS.get(name) is not None and "minimax_m3_msa_dcp" in name:
            # A per-rank MSA op (no shard_map: torch_tpu runs it on each rank): its fn on one topology device.
            try:
                if any(k != "T" for k, *_ in args):
                    raise NotImplementedError(f"non-tensor operands {[k for k, *_ in args]}")
                # A one-device TPU mesh around it (the kernels read the device kind from the context mesh).
                one_mesh = Mesh(devices[:1], ("x",))
                rep_ = jax.sharding.PartitionSpec()
                sds = [jax.ShapeDtypeStruct(*_jax_dtype_shape(x[1], x[2]), sharding=NamedSharding(one_mesh, rep_))
                       for x in args]
                f = jax.jit(jax.shard_map(JAX_OP_FNS[name], mesh=one_mesh, in_specs=(rep_,) * len(sds),
                                          out_specs=rep_, check_vma=False))
                comp = f.lower(*sds).compile()
                if os.environ.get("ARM_FIXTURE_HLO_DUMP"):
                    d_ = os.environ["ARM_FIXTURE_HLO_DUMP"]
                    os.makedirs(d_, exist_ok=True)
                    with open(os.path.join(d_, f"{short}_T{t}.hlo.txt"), "w") as fh:
                        fh.write(comp.as_text())
                mem = comp.memory_analysis()
                info = f"temp {mem.temp_size_in_bytes / 2**20:.1f} MiB" if mem is not None else "no memory analysis"
                AOT_RESULTS.append((short, t, "COMPILE_OK", info))
                print(f"[arm_fixture] aot {short} T{t} COMPILE_OK {info} (per rank, "
                      f"{time.perf_counter() - t0:.0f} s)", flush=True)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                line = next((ln.strip() for ln in msg.splitlines() if "vmem" in ln.lower() or "memory" in ln.lower()),
                            msg.splitlines()[0] if msg else type(e).__name__)
                AOT_RESULTS.append((short, t, "FAIL", f"{type(e).__name__}: {line[:300]}"))
                bad += 1
                print(f"[arm_fixture] aot {short} T{t} FAIL {type(e).__name__}: {line[:400]} (per rank)", flush=True)
            continue
        if rec is None:
            AOT_RESULTS.append((short, t, "FAIL", "no recorded shard_map body for this op (fixture gap)"))
            bad += 1
            print(f"[arm_fixture] aot {short} T{t} FAIL no recorded shard_map body (fixture gap)", flush=True)
            continue
        body, cpu_mesh, in_specs, out_specs, _ = rec
        try:
            if any(k not in ("T", "L") for k, *_ in args):
                raise NotImplementedError(f"non-tensor operands {[k for k, *_ in args]}")
            if "minimax_m3_msa_dcp" in name and cpu_mesh.devices.size == 1 and len(cpu_mesh.axis_names) == 2:
                # The fixture's DCP mesh is the single-device fallback (no torch.distributed): the served
                # (lane, DCP) mesh of dcp_mod.get_or_create_dcp_mesh.
                mesh = Mesh(devices.reshape(a["tp"] // a["dcp"], a["dcp"]), cpu_mesh.axis_names)
            else:
                mesh = Mesh(devices.reshape(cpu_mesh.devices.shape), cpu_mesh.axis_names)

            def leaf(spec_, sp):
                shape, jdt = _jax_dtype_shape(spec_[1], spec_[2])
                g = list(shape)
                for i, ax in enumerate(tuple(sp)):
                    for name_ in (ax if isinstance(ax, tuple) else (ax,)):
                        if name_ is not None:
                            g[i] *= mesh.shape[name_]
                return jax.ShapeDtypeStruct(tuple(g), jdt, sharding=NamedSharding(mesh, sp))

            sds = []
            for arg, sp in zip(args, in_specs):
                if arg[0] == "T":
                    sds.append(leaf(arg, sp))
                else:  # list operand (mkb group ops' pers / stks): the spec is a pytree prefix (one P) or per item
                    if any(x[0] != "T" for x in arg[1]):
                        raise NotImplementedError("nested non-tensor list operand")
                    sps = [sp] * len(arg[1]) if isinstance(sp, jax.sharding.PartitionSpec) else list(sp)
                    sds.append([leaf(x, q) for x, q in zip(arg[1], sps)])
            f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=tuple(in_specs), out_specs=out_specs,
                                      check_vma=False))
            comp = f.lower(*sds).compile()
            if os.environ.get("ARM_FIXTURE_HLO_DUMP"):  # the compiled op's HLO (copy / temp hunting)
                d_ = os.environ["ARM_FIXTURE_HLO_DUMP"]
                os.makedirs(d_, exist_ok=True)
                with open(os.path.join(d_, f"{short}_T{t}.hlo.txt"), "w") as fh:
                    fh.write(comp.as_text())
            mem = comp.memory_analysis()
            info = (f"temp {mem.temp_size_in_bytes / 2**20:.1f} MiB code "
                    f"{getattr(mem, 'generated_code_size_in_bytes', 0) / 2**20:.1f} MiB") if mem is not None else \
                "no memory analysis"
            AOT_RESULTS.append((short, t, "COMPILE_OK", info))
            print(f"[arm_fixture] aot {short} T{t} COMPILE_OK {info} ({time.perf_counter() - t0:.0f} s)", flush=True)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            line = next((ln.strip() for ln in msg.splitlines() if "vmem" in ln.lower() or "memory" in ln.lower()),
                        msg.splitlines()[0] if msg else type(e).__name__)
            AOT_RESULTS.append((short, t, "FAIL", f"{type(e).__name__}: {line[:300]}"))
            bad += 1
            print(f"[arm_fixture] aot {short} T{t} FAIL {type(e).__name__}: {line[:400]} "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
    return bad


def load_model(vllm_config):
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader import get_model_loader

    from vllm_torchtpu.layers.adapter.quantization import get_tpu_quantization_config

    vllm_config.device_config.device = torch.device("cpu")
    vllm_config.quant_config = get_tpu_quantization_config(vllm_config)
    loader = get_model_loader(vllm_config.load_config)
    with set_current_vllm_config(vllm_config):
        model = loader.load_model(vllm_config=vllm_config, model_config=vllm_config.model_config)
    return model


def arm(model, vllm_config, a) -> int:
    from vllm.config import set_current_vllm_config

    import vllm_torchtpu.envs as envs

    if a["spec_k"]:
        model.set_aux_hidden_state_layers(aux_layers(vllm_config))
    if envs.TPU_TP_PALLAS_ALL_REDUCE_MAX_BYTES > 0:
        fake_pallas_all_reduce(a["tp"])
    with set_current_vllm_config(vllm_config):
        if (envs.TPU_MINIMAX_M3_MK_BACKBONE and envs.TPU_MINIMAX_M3_MK_BACKBONE_MODE != "attn"
                and envs.TPU_MINIMAX_M3_MK_BACKBONE_RESTACK):
            from vllm_torchtpu.layers.adapter import mkb_layout

            mkb_layout.arm(model)
        if envs.TPU_MINIMAX_M3_MEGA_MOE_MAX_TOKENS > 0:
            from vllm_torchtpu.models.minimax_m3 import mega_moe

            mega_moe.arm(model)
        n = 0
        if envs.TPU_MINIMAX_M3_MK_BACKBONE:
            from vllm_torchtpu.models.minimax_m3 import mkb_backbone

            n = mkb_backbone.arm(model, vllm_config)
            paddings = token_paddings(vllm_config)
            route = mkb_backbone.arm_route_large(model, paddings)
            mkb_backbone.arm_ws(model, paddings, route)
    return n


def token_paddings(vllm_config) -> list:
    """The runner's num_tokens_paddings: TpuPlatform sets compile_sizes to the token padding buckets."""
    sizes = vllm_config.compilation_config.compile_sizes
    if not sizes:
        raise RuntimeError("arm_fixture: compilation_config.compile_sizes is empty (TpuPlatform sets it)")
    return [int(s) for s in sizes]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("env_file")
    p.add_argument("extra", nargs="*", help="KEY=VALUE overrides")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--trace", action="store_true", help="after arm: Dynamo-trace the decode forward per bucket")
    p.add_argument("--trace-backend", choices=("aot_eager", "eager"), default="aot_eager")
    p.add_argument("--blocks", type=int, default=512,
                   help="KV pages per stack for --trace / --aot (meta / fake tensors: no memory)")
    p.add_argument("--aot", action="store_true",
                   help="after arm: deviceless TPU compile of the MKB / Kernel A ops at the served buckets")
    p.add_argument("--aot-buckets", default="", help="comma list overriding the --aot buckets")
    args = p.parse_intermixed_args(argv)
    ab = [int(x) for x in args.aot_buckets.split(",") if x.strip()] or None
    return run(open(args.env_file).read(), args.extra, args.layers, trace=args.trace,
               aot=args.trace_backend == "aot_eager", blocks=args.blocks, tpu_aot=args.aot, aot_buckets=ab)


if __name__ == "__main__":
    sys.exit(main())
