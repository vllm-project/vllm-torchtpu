# SPDX-License-Identifier: Apache-2.0
"""q38 MTPD (ROOF-DEC R7): the MTP draft's vocabulary-parallel argmax on the Pallas head kernel (kernels/mtpd_head.py).

Keys (unregistered in envs.py; compilation/tpu_compiler.py keys the compile cache on them only when set):

* VLLM_TPU_MTPD_HEAD: unset / '' / '0' = off. runner/greedy_top_tokens.py then never imports this module and
  ``draft_top_token_ids`` is ``top_token_ids`` (the traced program is unchanged). Otherwise
  ``<mode>[,<kstrat>[,<tile>]]`` with mode r16 | f32, kstrat full | k256 | k512 (default full) and tile 1552 | 3104
  (default 1552); any other value raises at import (fail closed). Only the draft's head calls take it: draft step 0's
  token (spec_decode/eagle3.py ``_draft_propose_token``) and the fused loop's steps (spec_decode/mtp_fused_loop.py). The
  target's verify head is untouched.
* VLLM_TPU_MTPD_HEAD_CHECK=N (with the head key; DEV only): the first N proposes also run the stock draft head
  (``get_top_tokens``) on draft step 0's rows and count the requests whose token differs, on device; logged as
  'MTPD_HEAD_CHECK ...' every 200 checked proposes and at the N-th. Costs one more head per checked propose.

Contract (the draft keeps its shipped numerics): per rank the kernel returns the largest logit of its LM-head slice and the
first index attaining it; the ranks all-gather (value, global id) pairs as f32 (ids exact below 2**24) and every rank takes
the largest value, the lowest id on ties: the lowest rank, which owns the lower ids. That is the contract of
``LogitsProcessor.get_top_tokens`` (greedy_top_tokens.py module docstring). Whether the kernel's per-rank values are bitwise
the served XLA fusion's is measured on device (kit numerics block, then MTPD_HEAD_CHECK on served traffic).
"""

import os

import torch
from vllm.distributed import tensor_model_parallel_all_gather

from vllm_torchtpu.kernels import mtpd_head as _kernel
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_TPU_MTPD_HEAD"
CHECK_ENV = "VLLM_TPU_MTPD_HEAD_CHECK"
CHECK_LOG_EVERY = 200


def parse(value):
    """(mode, kstrat, tile) for a VLLM_TPU_MTPD_HEAD value, None when off; ValueError for anything else."""
    v = (value or "").strip()
    if v in ("", "0"):
        return None
    parts = [p.strip() for p in v.replace(":", ",").split(",")]  # q38 B1STK (B1-CLIMB-53): ':' also separates (recipe env lists split on ',')
    if len(parts) > 3 or not all(parts):
        raise ValueError(f"{ENV}={value!r}: want <mode>[,<kstrat>[,<tile>]]")
    mode = parts[0]
    kstrat = parts[1] if len(parts) > 1 else "full"
    try:
        tile = int(parts[2]) if len(parts) > 2 else _kernel.DEFAULT_TILE
    except ValueError as e:
        raise ValueError(f"{ENV}={value!r}: tile must be an integer") from e
    _kernel.check_config(mode, kstrat, tile)
    return mode, kstrat, tile


def parse_check(value) -> int:
    v = (value or "").strip()
    if v in ("", "0"):
        return 0
    n = int(v)
    if n < 0:
        raise ValueError(f"{CHECK_ENV}={value!r}: must be a non-negative integer")
    return n


CONFIG = parse(os.environ.get(ENV))
CHECK_N = parse_check(os.environ.get(CHECK_ENV)) if CONFIG is not None else 0


def _register(config):
    """The torch custom op of the kernel at ``config`` (TPU builds only). Registered at import, outside any traced frame,
    as kernels' ops are (layers/adapter/router_topk.py)."""
    if config is None:
        return None
    try:
        from torch_tpu._internal import pallas
    except ImportError:
        return None
    import jax

    mode, kstrat, tile = config

    def core(hidden: jax.Array, weight: jax.Array, valid: int) -> tuple[jax.Array, jax.Array]:
        logger.info("q38 MTPD_HEAD engaged: kernel %s rows %d", _kernel.kernel_name(mode, kstrat, tile), hidden.shape[0])  # q38 MTPD-ENG (B1STK-BUILD-1): trace-time engagement line, log only
        return _kernel.draft_head(hidden, weight, valid, mode=mode, kstrat=kstrat, tile=tile)

    op = pallas.jax_op(f"q38_mtpd::draft_head_{mode}_{kstrat}_t{tile}_v1", core)

    @op.register_fake
    def fake(hidden, weight, valid):
        rows = hidden.shape[0]
        return (hidden.new_empty((rows,), dtype=torch.float32), hidden.new_empty((rows,), dtype=torch.int32))

    return op


_OP = _register(CONFIG)


def _host_local_top(hidden, weight, valid, config):
    """The kernel in Pallas interpret mode on the host (CPU checks; never on a TPU tensor)."""
    import jax.numpy as jnp
    import ml_dtypes
    import numpy as np

    mode, kstrat, tile = config

    def to_jax(t):
        return jnp.asarray(t.detach().contiguous().cpu().view(torch.int16).numpy().view(ml_dtypes.bfloat16))

    val, idx = _kernel.draft_head(to_jax(hidden), to_jax(weight), valid, mode=mode, kstrat=kstrat, tile=tile,
                                  interpret=True)
    return torch.from_numpy(np.asarray(val, dtype=np.float32).copy()), torch.from_numpy(np.asarray(idx, dtype=np.int32).copy())


def local_top(owner, hidden_states, config=None):
    """This rank's (value f32 [rows], global id int64 [rows]) for ``owner``'s LM head (lm_head + logits_processor)."""
    config = CONFIG if config is None else config
    processor = owner.logits_processor
    head = owner.lm_head
    weight = head.weight
    if weight.dtype != torch.bfloat16 or hidden_states.dtype != torch.bfloat16:
        raise NotImplementedError(f"{ENV}: the draft head kernel takes a bf16 LM head and bf16 rows, got "
                                  f"{weight.dtype} / {hidden_states.dtype}; unset {ENV}")
    if float(getattr(processor, "scale", 1.0)) != 1.0 or getattr(processor, "soft_cap", None) is not None:
        raise NotImplementedError(f"{ENV}: the logits processor scales or soft-caps its logits; unset {ENV}")
    shard = head.shard_indices
    if int(getattr(shard, "num_added_elements", 0) or 0):
        raise NotImplementedError(f"{ENV}: an LM head with added vocabulary is not supported; unset {ENV}")
    rows = hidden_states.shape[0]
    valid = int(weight.shape[0]) - int(shard.num_org_vocab_padding)
    if valid <= 0:
        val = torch.full((rows,), float("-inf"), dtype=torch.float32, device=hidden_states.device)
        idx = torch.zeros((rows,), dtype=torch.int32, device=hidden_states.device)
    elif hidden_states.device.type == "tpu" and _OP is not None and config == CONFIG:
        val, idx = _OP(hidden_states, weight, valid)
    else:
        val, idx = _host_local_top(hidden_states, weight, valid, config)
        val, idx = val.to(hidden_states.device), idx.to(hidden_states.device)
    return val, idx.to(torch.int64) + int(shard.org_vocab_start_index)


def merge_pairs(pairs):
    """[rows, 2 * ranks] f32 (value, id) pairs, rank-major -> int32 [rows]: the largest value, the lowest id on ties."""
    values = pairs[:, 0::2]
    ids = pairs[:, 1::2]
    best = values.amax(dim=-1, keepdim=True)
    lowest = torch.where(values == best, ids, torch.full_like(ids, float("inf"))).amin(dim=-1)
    return lowest.to(torch.int32)


def draft_top_token_ids(owner, hidden_states, config=None):
    """The greedy draft token of each row, int32 [rows], like ``greedy_top_tokens.top_token_ids``."""
    val, gid = local_top(owner, hidden_states, config)
    # q38 MTPCR (B1-CLIMB-52): the stock fusion hands get_top_tokens a bf16 per-rank maximum (served HLO
    # convolution_reduce_fusion -> bf16[rows]), so the cross-rank pick compares bf16 values, lowest rank on ties. Round
    # here too: a no-op in r16 mode, and in f32 mode it keeps the per-rank index of the f32 compare while the cross-rank
    # pick sees the same bf16 values as the stock path.
    val = val.to(torch.bfloat16).to(torch.float32)
    pair = torch.stack([val, gid.to(torch.float32)], dim=-1)
    if owner.lm_head.tp_size > 1:
        pair = tensor_model_parallel_all_gather(pair, dim=-1)
    return merge_pairs(pair)


# ------------------------------------------------------------------ VLLM_TPU_MTPD_HEAD_CHECK (draft step 0, DEV only)
def check_left(proposer) -> bool:
    return CHECK_N > 0 and proposer.__dict__.get("_mtpd_check_calls", 0) < CHECK_N


def check_step0(proposer, hidden, tokens, num_reqs) -> None:
    """Counts, on device, the requests whose step-0 draft token differs from the stock head's on the same rows."""
    d = proposer.__dict__
    ref = proposer._draft_propose_token_stock(hidden)
    n = int(num_reqs)
    diff = (ref[:n].to(torch.int32) != tokens[:n].to(torch.int32)).sum().reshape(1).to(torch.int32)
    if d.get("_mtpd_check_mismatch") is None:
        d["_mtpd_check_mismatch"] = torch.zeros(1, dtype=torch.int32, device=tokens.device)
    d["_mtpd_check_mismatch"] += diff
    d["_mtpd_check_rows"] = d.get("_mtpd_check_rows", 0) + n
    d["_mtpd_check_calls"] = d.get("_mtpd_check_calls", 0) + 1
    calls = d["_mtpd_check_calls"]
    if calls % CHECK_LOG_EVERY == 0 or calls == CHECK_N:
        logger.info("MTPD_HEAD_CHECK proposes=%d rows=%d mismatched=%d config=%s", calls, d["_mtpd_check_rows"],
                    int(d["_mtpd_check_mismatch"].cpu().item()), ",".join(str(c) for c in CONFIG))
