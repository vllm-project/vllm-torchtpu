# SPDX-License-Identifier: Apache-2.0
"""Debug-only dump of the target's MoE routing on sampled verify steps.

``VLLM_TPU_MOE_ROUTE_DUMP=N``: every target MoE layer that the fused MoE decode
kernel armed writes its step's valid-row count and its ``topk_ids`` into a
module buffer (``fused_moe_decode``), with the same donating row update as the
QSA selection dump (selection_dump.py); the runner saves the first N rows. Row 0
of the buffer holds the count in every column, rows 1.. the routing. The buffer
has a row for every row a step can have (``bind``), so the write takes no slice
of the traced row count: a slice to a constant guards that count, and next to
the QSA row-shard guard (at most 64 slots x 4 rows) a 256-row slice pins it.
``VLLM_TPU_MOE_ROUTE_DUMP_AT`` picks the steps, ``"<start>:<dt>:<n>"``: start
``xprof`` takes the first sample on the first verify step after this worker's
profiler starts, so the counts come from the steps the trace times; a number
counts that many seconds from the first verify step with at least
``MIN_REQUESTS`` requests of ``K + 1`` rows, as ``VLLM_TPU_QSA_SEL_DUMP_AT``
does. Then one sample every ``dt`` seconds, ``n`` samples. On a sampled step
tensor-parallel rank 0 reads the buffers back, saves them to
``$CDK_OUTPUT_DIR/moeroute`` and logs a summary line. With the flag unset
nothing is registered and the forward is unchanged.

The statistics follow the fused MoE decode kernel's routed mode: global expert
ids, ``EXPERTS_PER_RANK`` experts a rank (expert-parallel rank ``id // 64``), and
per expert the 8-row blocks holding at least one of its rows, run in tiles of
8 blocks (ROUTED_BLOCK, routed_tile_rows).
"""

import json
import os
import threading
import time
from typing import Any

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

EXPERTS_PER_RANK = 64
EP_RANKS = 8
BLOCK = 8
TILE_ROWS = 64
MIN_REQUESTS = 16

_state: dict[str, Any] = {
    "first": None,
    "due": None,
    "taken": 0,
    "busy": False,
    "profile": None,
}


def _moe_layers(model) -> list[tuple[str, torch.nn.Module]]:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    return [
        (getattr(m, "layer_name", "?"), m.routed_experts)
        for m in model.modules()
        if isinstance(m, MoERunner)
    ]


def bind(target_model, max_num_tokens: int) -> int:
    """Registers the dump buffer on every target MoE layer; returns the count.

    max_num_tokens: the largest padded step (the runner's last token bucket)."""
    rows = envs.VLLM_TPU_MOE_ROUTE_DUMP
    if not rows:
        return 0
    layers = _moe_layers(target_model)
    for _, layer in layers:
        buf = torch.full(
            (max(rows, max_num_tokens) + 1, layer.moe_config.experts_per_token),
            -1,
            dtype=torch.int32,
            device=layer.w13_weight.device,
        )
        layer.register_buffer("_routing_dump", buf, persistent=False)
    logger.info(
        "MoE routing dump: %d target layers, %d rows saved, buffers of %d rows",
        len(layers),
        rows,
        max(rows, max_num_tokens) + 1,
    )
    return len(layers)


def on_profile(is_start: bool) -> None:
    """Notes the first profiler start (the ``xprof`` schedule)."""
    if envs.VLLM_TPU_MOE_ROUTE_DUMP and is_start and _state["profile"] is None:
        _state["profile"] = time.monotonic()


def _schedule() -> tuple[str, float, int]:
    # ":" separates the fields so the value fits a comma-separated env list.
    start, dt, n = envs.VLLM_TPU_MOE_ROUTE_DUMP_AT.split(":")
    if start != "xprof":
        float(start)
    return start, float(dt), int(n)


def _tp_rank() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:  # noqa: BLE001
        return int(os.environ.get("RANK", "0"))


def after_forward(runner, num_reqs: int, num_tokens: int, chunk_index: int) -> None:
    """Saves the routing buffers when this step is a sampled verify step.

    num_tokens: the step's padded row count (the MoE call's m)."""
    if not envs.VLLM_TPU_MOE_ROUTE_DUMP or chunk_index != 0:
        return
    start, dt, n = _schedule()
    if _state["taken"] >= n or _state["busy"]:
        return
    if start == "xprof" and _state["profile"] is None:
        return
    qsl = runner.query_start_loc_np[: num_reqs + 1].astype(np.int64)
    rows_per_req = np.diff(qsl)
    k1 = int(np.bincount(rows_per_req).argmax()) if len(rows_per_req) else 0
    if not (k1 > 1 and int(np.sum(rows_per_req == k1)) >= MIN_REQUESTS):
        return
    now = time.monotonic()
    if _state["first"] is None:
        _state["first"] = now
        _state["due"] = now if start == "xprof" else now + float(start)
        logger.info(
            "MoE routing dump: first %s verify step (%d requests)",
            "profiled" if start == "xprof" else "",
            num_reqs,
        )
    if now < _state["due"]:
        return
    sample = _state["taken"]
    _state["taken"] += 1
    _state["due"] = now + dt
    if _tp_rank() != 0:
        return
    layers = _moe_layers(runner.model)
    if not layers or getattr(layers[0][1], "_routing_dump", None) is None:
        return
    rows = min(int(num_tokens), envs.VLLM_TPU_MOE_ROUTE_DUMP)
    dumps = np.stack(
        [layer._routing_dump[: rows + 1].cpu().numpy() for _, layer in layers]
    )
    rows = min(rows, dumps.shape[1] - 1)
    meta = {
        "sample": sample,
        "elapsed": now - _state["first"],
        "since_profile": None if _state["profile"] is None else now - _state["profile"],
        "m": int(num_tokens),
        "tokens": int(qsl[-1]),
        "requests": int(num_reqs),
        "layers": [name for name, _ in layers],
    }
    _state["busy"] = True
    threading.Thread(
        target=_save,
        args=(meta, dumps[:, 0, 0].copy(), dumps[:, 1 : rows + 1].copy(), qsl),
        daemon=True,
    ).start()


def _save(meta, valid, topk_ids, qsl) -> None:
    try:
        out = os.path.join(os.environ.get("CDK_OUTPUT_DIR", "/tmp"), "moeroute")
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f"sample{meta['sample']:02d}.npz")
        tmp = f"/tmp/moeroute_sample{meta['sample']:02d}.npz"
        np.savez_compressed(
            tmp,
            topk_ids=topk_ids,
            valid=valid,
            query_start_loc=qsl,
            meta=np.array(json.dumps(meta)),
        )
        with open(tmp, "rb") as src, open(path, "wb") as dst:
            dst.write(src.read())
        os.remove(tmp)
        stats = summarize([layer_stats(ids, int(v)) for ids, v in zip(topk_ids, valid)])
        logger.info(
            "MOEROUTE sample=%d t=%.1fs since_profile=%s m=%d tokens=%d layers=%d "
            "file=%s %s",
            meta["sample"],
            meta["elapsed"],
            "-" if meta["since_profile"] is None else f"{meta['since_profile']:.1f}s",
            meta["m"],
            meta["tokens"],
            len(valid),
            path,
            json.dumps(stats, sort_keys=True),
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("MoE routing dump sample %d failed: %r", meta["sample"], e)
    finally:
        _state["busy"] = False


def layer_stats(
    topk_ids: np.ndarray,
    rows: int,
    experts_per_rank: int = EXPERTS_PER_RANK,
    ranks: int = EP_RANKS,
    block: int = BLOCK,
    tile_rows: int = TILE_ROWS,
) -> dict:
    """Counts the touched experts, routed rows and tiles of each EP rank.

    topk_ids: [m, top_k] global expert ids of one layer's step; rows: the
    leading rows that count (the valid rows, or m for every row the call
    takes). An expert's tiles: ceil(blocks / (tile_rows / block)) over the
    `block`-row blocks holding at least one of its rows."""
    ids = np.asarray(topk_ids)[: max(int(rows), 0)].astype(np.int64)
    experts = experts_per_rank * ranks
    hit = np.zeros((len(ids), experts), dtype=bool)
    if len(ids):
        hit[np.arange(len(ids))[:, None], ids] = True
    nblk = -(-len(ids) // block)
    blocks = np.zeros((nblk * block, experts), dtype=bool)
    blocks[: len(ids)] = hit
    per_expert = blocks.reshape(nblk, block, experts).any(axis=1).sum(axis=0)
    tiles = -(-per_expert // (tile_rows // block))
    by_rank = lambda a: a.reshape(ranks, experts_per_rank)  # noqa: E731
    touched = by_rank(hit.any(axis=0)).sum(axis=1)
    routed = by_rank(hit.sum(axis=0)).sum(axis=1)
    rank_tiles = by_rank(tiles).sum(axis=1)
    busiest = int(np.argmax(rank_tiles))
    return {
        "rows": int(len(ids)),
        "touched": touched.astype(int).tolist(),
        "routed": routed.astype(int).tolist(),
        "tiles": rank_tiles.astype(int).tolist(),
        "busiest": busiest,
        "busiest_tiles": int(rank_tiles[busiest]),
        "busiest_touched": int(touched[busiest]),
    }


def summarize(per_layer: list[dict]) -> dict:
    """Sums the busiest-rank tiles and touched experts over a step's layers."""
    if not per_layer:
        return {}
    bt = [s["busiest_tiles"] for s in per_layer]
    mean_tiles = [float(np.mean(s["tiles"])) for s in per_layer]
    return {
        "rows": per_layer[0]["rows"],
        "busiest_tiles_sum": int(sum(bt)),
        "busiest_tiles_max": int(max(bt)),
        "mean_rank_tiles_sum": round(sum(mean_tiles), 1),
        "imbalance": round(sum(bt) / max(sum(mean_tiles), 1e-9), 3),
        "touched_mean": round(
            float(np.mean([np.mean(s["touched"]) for s in per_layer])), 1
        ),
    }
