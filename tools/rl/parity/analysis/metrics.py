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
"""Metric definitions and computations for RL sampler-vs-trainer parity.

Every parity metric in the harness is documented and computed here so the
CLI, regression gates, and HTML report share one source of truth.

Sign convention
---------------
For every token position `j` with target token `t_j`:

    delta_j = log p_sampler(t_j | t_<j) - log p_trainer(t_j | t_<j)

The importance-sampling ratio seen by the RL loss is:

    r_j = pi_trainer(t_j | t_<j) / pi_sampler(t_j | t_<j) = exp(-delta_j)

Metric families
---------------
1. Per-token logprob error (`token_metrics`):
   - `mean_signed`: mean(delta_j). Systematic bias (> 0 means sampler assigns
     higher probability than trainer; < 0 means sampler is less confident).
   - `abs_mean`, `abs_p50`, `abs_p99`, `abs_p999`, `abs_max`: magnitude
     distribution of |delta_j| in nats. Tail quantiles (p99, p99.9) drive
     importance-ratio spikes in RL.
   - `frac_abs_gt_1`, `frac_abs_gt_10`: fraction of scored tokens with
     |delta_j| > 1 nat (~2.7x prob ratio) or > 10 nats (~22,000x).
   - `per_token_oob`: fraction of scored tokens whose single-token ratio
     exp(-delta_j) falls outside `[ratio_min, ratio_max]`.
   - `top1_flip_rate`: fraction of scored positions where the argmax token
     differs between sampler and trainer.
   - `topk_overlap`: mean Jaccard/set overlap of the top-k token IDs.
   - `entropy_diff_mean`: mean(H_sampler - H_trainer) in nats.
   - `num_outside_topk_sampler` / `num_outside_topk_trainer`: under top-k
     renormalization (`topk_renormalize`), count of tokens whose logprob is
     -inf because the token fell outside that side's top-k truncation.

2. Sequence-level importance ratio / seq-mask-TIS (`sequence_metrics`):
   - For each trajectory, over OUTPUT tokens (`loss_mask == 1`), with
     non-finite deltas zeroed:
         log_ratio = mean(log p_trainer - log p_sampler) = -mean(delta)
         g = exp(log_ratio)
   - A sequence is rejected (OOB) when `g < ratio_min` or `g > ratio_max`
     (default band `[0.999, 1.002]`).
   - `is_oob_ratio`: fraction of sequences rejected; broken down by
     `num_below`, `num_above`, and sequence-length buckets (`LENGTH_EDGES`).

3. Diagnostic buckets (`diagnostic_buckets`):
   - `position`: 8 equal-count relative-position bins across each
     trajectory's OUTPUT tokens (head -> torso -> tail drift).
   - `confidence`: OUTPUT tokens binned by `log p_sampler`
     (`CONFIDENCE_EDGES = (-1.0, -0.1, -0.01)`).
   - `entropy`: OUTPUT tokens binned by trainer next-token entropy H in nats
     (`ENTROPY_EDGES = (0.1, 0.5, 1.5)`) to isolate uncertain tokens.

4. MoE router agreement (`router_metrics`):
   - `per_layer_exact`: per MoE layer, fraction of tokens whose sorted set of
     routed top-k experts matches exactly between sampler and trainer.
   - `per_layer_overlap`: per MoE layer, mean fraction of shared experts.
   - `mean_exact`: mean of `per_layer_exact` across all MoE layers.

5. Per-layer residual-stream alignment (`hidden_metrics`):
   - At each capture point (e.g. `embed`, `layer{i}.attn`, `layer{i}`,
     `final_norm`):
     - `rel_l2_median`, `rel_l2_mean`, `rel_l2_p90`: ||h_s - h_t||_2 / ||h_t||_2
     - `cosine_mean`, `cosine_min`: cosine similarity between h_s and h_t
     - `delta_rel_l2_median`: rel L2 of the sublayer/layer increment
       `(h_s - prev_h_s) - (h_t - prev_h_t)` normalized by `||h_t - prev_h_t||`,
       separating newly introduced error from carried error.
   - `first_exceeding`: first depth point whose median rel L2 exceeds each
     threshold in `HIDDEN_THRESHOLDS = (0.01, 0.03, 0.1)`.
   - `largest_growth`: top-5 depth points by single-step increase in median
     rel L2.
"""

import dataclasses

import numpy as np

from tools.rl.parity.core.schema import Dataset, HiddenFile, ScoreFile

NUM_POSITION_BUCKETS = 8
# Sampler-confidence buckets on logp_sampler: < -1, < -0.1, < -0.01, >= -0.01.
CONFIDENCE_EDGES = (-1.0, -0.1, -0.01)
# Trainer next-token entropy buckets (nats): < 0.1, < 0.5, < 1.5, >= 1.5.
ENTROPY_EDGES = (0.1, 0.5, 1.5)
# Sequence-length buckets on the number of OUTPUT tokens.
LENGTH_EDGES = (1024, 4096, 16384)
ROUTER_ABSENT = np.iinfo(np.uint16).max
# Hidden-state position buckets on the token position within its trajectory.
HIDDEN_POSITION_EDGES = (1024, 4096, 8192, 16384, 32768)
# Relative L2 errors whose first crossing along depth is reported.
HIDDEN_THRESHOLDS = (0.01, 0.03, 0.1)
_CHUNK = 1 << 16


@dataclasses.dataclass(frozen=True)
class Band:
    """Acceptance band for the sequence-level geometric-mean importance ratio."""

    ratio_min: float = 0.999
    ratio_max: float = 1.002


@dataclasses.dataclass(frozen=True)
class MetricDef:
    """Machine-readable documentation for one parity metric."""

    id: str
    group: str
    name: str
    formula: str
    unit: str
    lower_is_better: bool | None
    description: str


METRIC_DEFINITIONS: tuple[MetricDef, ...] = (
    MetricDef(
        id="sequence.is_oob_ratio",
        group="sequence",
        name="Seq-mask-TIS OOB rate",
        formula=(
            "frac(exp(mean(logp_trainer - logp_sampler)) not in [ratio_min, ratio_max])"
        ),
        unit="fraction",
        lower_is_better=True,
        description=(
            "Share of trajectories dropped by sequence-level importance-ratio masking."
        ),
    ),
    MetricDef(
        id="output.abs_mean",
        group="token",
        name="Mean |delta|",
        formula="mean(|logp_sampler - logp_trainer|)",
        unit="nats",
        lower_is_better=True,
        description="Average absolute log-probability gap over OUTPUT tokens.",
    ),
    MetricDef(
        id="output.abs_p99",
        group="token",
        name="p99 |delta|",
        formula="quantile_0.99(|logp_sampler - logp_trainer|)",
        unit="nats",
        lower_is_better=True,
        description="99th-percentile absolute log-probability gap over OUTPUT tokens.",
    ),
    MetricDef(
        id="output.abs_p999",
        group="token",
        name="p99.9 |delta|",
        formula="quantile_0.999(|logp_sampler - logp_trainer|)",
        unit="nats",
        lower_is_better=True,
        description=(
            "99.9th-percentile tail log-probability gap; "
            "sensitive to rare outlier spikes."
        ),
    ),
    MetricDef(
        id="output.mean_signed",
        group="token",
        name="Mean signed delta",
        formula="mean(logp_sampler - logp_trainer)",
        unit="nats",
        lower_is_better=None,
        description=(
            "Directional bias (+ means sampler is more confident than trainer)."
        ),
    ),
    MetricDef(
        id="output.top1_flip_rate",
        group="token",
        name="Top-1 flip rate",
        formula="frac(argmax(p_sampler) != argmax(p_trainer))",
        unit="fraction",
        lower_is_better=True,
        description=(
            "Share of positions where sampler and trainer disagree on top-1 token."
        ),
    ),
    MetricDef(
        id="output.topk_overlap",
        group="token",
        name="Top-k overlap",
        formula="mean(|topk_sampler intersect topk_trainer| / k)",
        unit="fraction",
        lower_is_better=False,
        description=(
            "Average fraction of shared tokens between sampler and trainer top-k sets."
        ),
    ),
    MetricDef(
        id="router.mean_exact",
        group="router",
        name="MoE router exact match",
        formula="mean_layer(frac(sort(experts_sampler) == sort(experts_trainer)))",
        unit="fraction",
        lower_is_better=False,
        description=(
            "Fraction of tokens routed to the exact same expert set across MoE layers."
        ),
    ),
    MetricDef(
        id="hidden_states.final_norm.rel_l2_median",
        group="hidden",
        name="Final hidden rel L2",
        formula="median(||h_sampler - h_trainer||_2 / ||h_trainer||_2)",
        unit="ratio",
        lower_is_better=True,
        description=(
            "Relative L2 residual-stream divergence at final_norm before the LM head."
        ),
    ),
    MetricDef(
        id="hidden_states.delta_rel_l2_median",
        group="hidden",
        name="Sublayer increment rel L2",
        formula="median(||(dh_s) - (dh_t)||_2 / ||dh_t||_2)",
        unit="ratio",
        lower_is_better=True,
        description=(
            "Relative L2 error of what a single sublayer/layer added "
            "(isolates error origin)."
        ),
    ),
)


def _quantile(x: np.ndarray, q: float) -> float:
    return float(np.quantile(x, q)) if x.size else float("nan")


def _topk_overlap(ids_a: np.ndarray, ids_b: np.ndarray) -> np.ndarray:
    k = min(ids_a.shape[1], ids_b.shape[1])
    out = np.empty(ids_a.shape[0], dtype=np.float32)
    for start in range(0, ids_a.shape[0], _CHUNK):
        a = ids_a[start : start + _CHUNK, :k]
        b = ids_b[start : start + _CHUNK, :k]
        hits = (a[:, :, None] == b[:, None, :]).any(axis=-1).sum(axis=-1)
        out[start : start + _CHUNK] = hits / k
    return out


def topk_renormalize(score: ScoreFile, token_ids: np.ndarray, k: int) -> ScoreFile:
    """Scores under top-k sampling: each position's distribution truncated to
    its own k most likely tokens and renormalized.

    A token outside the top-k could not have been sampled; its logprob is
    -inf. Requires k <= the number of top-k entries the scorer stored.
    """
    if k > score.topk_ids.shape[1]:
        raise ValueError(
            f"top-k {k} > the {score.topk_ids.shape[1]} logprobs {score.backend} "
            "stored per position; rescore with scoring.top_k >= k."
        )
    top_lp = score.topk_logprobs[:, :k].astype(np.float64)
    peak = np.nanmax(top_lp, axis=1, keepdims=True)
    lse = (peak + np.log(np.nansum(np.exp(top_lp - peak), axis=1, keepdims=True)))[:, 0]
    inside = (score.topk_ids[:, :k] == token_ids[:, None]).any(axis=1)
    logprob = np.where(inside, score.token_logprob - lse, -np.inf)
    logprob[np.isnan(score.token_logprob)] = np.nan
    renorm = top_lp - lse[:, None]
    entropy = -(np.exp(renorm) * renorm).sum(axis=1)
    return dataclasses.replace(
        score,
        mode=f"{score.mode}_top{k}",
        token_logprob=logprob.astype(np.float32),
        topk_ids=score.topk_ids[:, :k],
        topk_logprobs=renorm.astype(np.float32),
        entropy=entropy.astype(np.float32),
    )


def distribution_variants(
    dataset: Dataset,
    samplers: dict[str, ScoreFile],
    trainer: ScoreFile,
    top_k: int | None,
) -> dict[str, tuple[ScoreFile, ScoreFile]]:
    """mode -> (sampler, trainer): the full softmax, plus top-k when given."""
    variants = {mode: (sampler, trainer) for mode, sampler in samplers.items()}
    if top_k:
        token_ids = dataset.token_ids
        trainer_k = topk_renormalize(trainer, token_ids, top_k)
        for mode, sampler in samplers.items():
            variants[f"{mode}_top{top_k}"] = (
                topk_renormalize(sampler, token_ids, top_k),
                trainer_k,
            )
    return variants


def token_metrics(
    sampler: ScoreFile, trainer: ScoreFile, select: np.ndarray, band: Band
) -> dict:
    """Distribution of per-token deltas over the positions in `select`."""
    delta = sampler.token_logprob[select] - trainer.token_logprob[select]
    finite = np.isfinite(delta)
    d = delta[finite].astype(np.float64)
    ad = np.abs(d)
    ratio = np.exp(-d)
    # decode / replay score the assistant turns only; NaN elsewhere.
    scored = ~np.isnan(sampler.token_logprob[select])
    out = {
        "num_tokens": int(select.sum()),
        "num_scored": int(scored.sum()),
        "num_nonfinite": int((~finite).sum()),
        "num_outside_topk_sampler": int(
            np.isneginf(sampler.token_logprob[select]).sum()
        ),
        "num_outside_topk_trainer": int(
            np.isneginf(trainer.token_logprob[select]).sum()
        ),
        "mean_signed": float(d.mean()) if d.size else float("nan"),
        "abs_mean": float(ad.mean()) if d.size else float("nan"),
        "abs_p50": _quantile(ad, 0.5),
        "abs_p99": _quantile(ad, 0.99),
        "abs_p999": _quantile(ad, 0.999),
        "abs_max": float(ad.max()) if d.size else float("nan"),
        "frac_abs_gt_1": float((ad > 1).mean()) if d.size else float("nan"),
        "frac_abs_gt_10": float((ad > 10).mean()) if d.size else float("nan"),
        "per_token_oob": (
            float(((ratio < band.ratio_min) | (ratio > band.ratio_max)).mean())
            if d.size
            else float("nan")
        ),
    }
    ids_s = sampler.topk_ids[select][scored]
    ids_t = trainer.topk_ids[select][scored]
    out["top1_flip_rate"] = (
        float((ids_s[:, 0] != ids_t[:, 0]).mean()) if ids_s.size else float("nan")
    )
    out["topk_overlap"] = (
        float(_topk_overlap(ids_s, ids_t).mean()) if ids_s.size else float("nan")
    )
    if sampler.entropy is not None and trainer.entropy is not None:
        dh = sampler.entropy[select][scored] - trainer.entropy[select][scored]
        out["entropy_diff_mean"] = float(np.nanmean(dh)) if dh.size else float("nan")
    return out


def _bucketed(values: np.ndarray, buckets: np.ndarray, num_buckets: int) -> list[dict]:
    rows = []
    for b in range(num_buckets):
        v = values[(buckets == b) & np.isfinite(values)]
        ad = np.abs(v)
        rows.append(
            {
                "count": int(v.size),
                "signed_mean": float(v.mean()) if v.size else float("nan"),
                "abs_mean": float(ad.mean()) if v.size else float("nan"),
                "abs_p99": _quantile(ad, 0.99),
            }
        )
    return rows


def diagnostic_buckets(
    dataset: Dataset, sampler: ScoreFile, trainer: ScoreFile
) -> dict:
    """Delta by relative position, and over OUTPUT tokens by sampler
    confidence and by trainer entropy (where the policy is uncertain)."""
    delta = sampler.token_logprob - trainer.token_logprob
    out_mask = dataset.loss_mask.astype(bool)
    position = np.full(delta.shape, -1, dtype=np.int64)
    offsets = dataset.offsets
    for i in range(len(dataset.trajectories)):
        idx = np.flatnonzero(out_mask[offsets[i] : offsets[i + 1]]) + offsets[i]
        if idx.size:
            rel = np.arange(idx.size) * NUM_POSITION_BUCKETS // idx.size
            position[idx] = rel
    confidence = np.digitize(sampler.token_logprob, CONFIDENCE_EDGES)
    out_delta = np.where(out_mask, delta, np.nan)
    buckets = {
        "position": _bucketed(delta, position, NUM_POSITION_BUCKETS),
        "confidence": _bucketed(out_delta, confidence, len(CONFIDENCE_EDGES) + 1),
        "confidence_edges": list(CONFIDENCE_EDGES),
        "entropy": None,
        "entropy_edges": list(ENTROPY_EDGES),
    }
    if trainer.entropy is not None:
        entropy = np.digitize(trainer.entropy, ENTROPY_EDGES)
        buckets["entropy"] = _bucketed(out_delta, entropy, len(ENTROPY_EDGES) + 1)
    return buckets


def sequence_metrics(
    dataset: Dataset, sampler: ScoreFile, trainer: ScoreFile, band: Band
) -> dict:
    """Seq-mask-TIS importance-ratio metrics over OUTPUT tokens per sequence."""
    delta = sampler.token_logprob - trainer.token_logprob
    delta = np.where(np.isfinite(delta), delta, 0.0)
    out_mask = dataset.loss_mask.astype(bool)
    offsets = dataset.offsets
    log_lo, log_hi = np.log(band.ratio_min), np.log(band.ratio_max)
    rows = []
    for i, traj in enumerate(dataset.trajectories):
        sl = slice(offsets[i], offsets[i + 1])
        d = delta[sl][out_mask[sl]]
        if not d.size:
            continue
        log_ratio = float(-d.mean())
        rows.append(
            {
                "id": traj.id,
                "num_output_tokens": int(d.size),
                "log_ratio": log_ratio,
                "below": bool(log_ratio < log_lo),
                "above": bool(log_ratio > log_hi),
            }
        )
    n = len(rows)
    below = sum(r["below"] for r in rows)
    above = sum(r["above"] for r in rows)
    lengths = np.array([r["num_output_tokens"] for r in rows])
    rejected = np.array([r["below"] or r["above"] for r in rows])
    length_bucket = np.digitize(lengths, LENGTH_EDGES)
    by_length = []
    for b in range(len(LENGTH_EDGES) + 1):
        sel = length_bucket == b
        by_length.append(
            {
                "count": int(sel.sum()),
                "is_oob_ratio": (
                    float(rejected[sel].mean()) if sel.any() else float("nan")
                ),
            }
        )
    return {
        "num_sequences": n,
        "is_oob_ratio": (below + above) / n if n else float("nan"),
        "num_below": below,
        "num_above": above,
        "median_log_ratio": (
            float(np.median([r["log_ratio"] for r in rows])) if n else float("nan")
        ),
        "by_length": by_length,
        "length_edges": list(LENGTH_EDGES),
        "per_sequence": rows,
    }


def router_metrics(sampler: ScoreFile, trainer: ScoreFile) -> dict | None:
    """Per-layer agreement of the routed expert sets, over every position."""
    if sampler.routed_experts is None or trainer.routed_experts is None:
        return None
    a, b = sampler.routed_experts, trainer.routed_experts
    if a.shape != b.shape:
        raise ValueError(
            f"routed_experts shapes differ: sampler {a.shape}, trainer "
            f"{b.shape}; both sides must report every MoE layer's top-k."
        )
    num_layers, k = a.shape[1], a.shape[2]
    exact = np.zeros(num_layers)
    overlap = np.zeros(num_layers)
    count = np.zeros(num_layers)
    for start in range(0, a.shape[0], _CHUNK):
        ca = np.sort(a[start : start + _CHUNK], axis=-1)
        cb = np.sort(b[start : start + _CHUNK], axis=-1)
        valid = ~((ca == ROUTER_ABSENT).any(-1) | (cb == ROUTER_ABSENT).any(-1))
        same = (ca == cb).all(-1) & valid
        hits = (ca[..., :, None] == cb[..., None, :]).any(-1).sum(-1) / k
        exact += same.sum(0)
        overlap += np.where(valid, hits, 0).sum(0)
        count += valid.sum(0)
    count = np.maximum(count, 1)
    return {
        "per_layer_exact": (exact / count).tolist(),
        "per_layer_overlap": (overlap / count).tolist(),
        "mean_exact": float((exact / count).mean()),
    }


def hidden_metrics(dataset: Dataset, sampler: HiddenFile, trainer: HiddenFile) -> dict:
    """Per capture point: how far the sampler's residual stream is from the
    trainer's, over the positions both captured.

    Per token, rel_l2 = ||h_s - h_t|| / ||h_t|| and the cosine; `delta_rel_l2`
    is the rel_l2 of the point's increment over the previous point (what the
    sublayer or layer added), which separates new error from carried error.
    """
    for h in (sampler, trainer):
        if h.dataset_sha256 != dataset.sha256:
            raise ValueError(
                f"{h.backend} hidden states were captured on another dataset."
            )
    positions, si, ti = np.intersect1d(
        sampler.positions, trainer.positions, return_indices=True
    )
    if positions.size == 0:
        raise ValueError("sampler and trainer captured no common position.")
    points = [p for p in sampler.points if p in trainer.points]
    traj = np.searchsorted(dataset.offsets, positions, side="right") - 1
    local = positions - dataset.offsets[traj]
    bucket = np.searchsorted(HIDDEN_POSITION_EDGES, local, side="right")
    num_buckets = len(HIDDEN_POSITION_EDGES) + 1
    trajs = np.unique(traj)
    rows = []
    by_bucket = np.full((len(points), num_buckets), np.nan)
    by_traj = np.full((len(points), trajs.size), np.nan)
    prev_s = prev_t = None
    for p, name in enumerate(points):
        s = sampler.point(sampler.points.index(name))[si]
        t = trainer.point(trainer.points.index(name))[ti]
        d = s - t
        t_norm = np.linalg.norm(t, axis=-1)
        err = np.linalg.norm(d, axis=-1)
        rel = err / np.maximum(t_norm, 1e-30)
        cos = (s * t).sum(-1) / np.maximum(np.linalg.norm(s, axis=-1) * t_norm, 1e-30)
        row = {
            "point": name,
            "rel_l2_median": float(np.median(rel)),
            "rel_l2_mean": float(rel.mean()),
            "rel_l2_p90": _quantile(rel, 0.9),
            "cosine_mean": float(cos.mean()),
            "cosine_min": float(cos.min()),
            "max_abs": float(np.abs(d).max()),
            "err_norm_mean": float(err.mean()),
            "ref_norm_mean": float(t_norm.mean()),
            "delta_rel_l2_median": None,
        }
        if prev_s is not None and name != "final_norm":
            dt = t - prev_t
            derr = np.linalg.norm((s - prev_s) - dt, axis=-1)
            drel = derr / np.maximum(np.linalg.norm(dt, axis=-1), 1e-30)
            row["delta_rel_l2_median"] = float(np.median(drel))
        if name != "final_norm":
            prev_s, prev_t = s, t
        for b in range(num_buckets):
            if (bucket == b).any():
                by_bucket[p, b] = np.median(rel[bucket == b])
        for k, j in enumerate(trajs):
            by_traj[p, k] = np.median(rel[traj == j])
        rows.append(row)
    medians = [r["rel_l2_median"] for r in rows]
    first = {
        str(th): next((r["point"] for r in rows if r["rel_l2_median"] > th), None)
        for th in HIDDEN_THRESHOLDS
    }
    growth = [
        (medians[i] - medians[i - 1], points[i])
        for i in range(1, len(points))
        if points[i] != "final_norm"
    ]
    return {
        "num_positions": int(positions.size),
        "dtypes": {"sampler": sampler.dtype, "trainer": trainer.dtype},
        "points": rows,
        "first_exceeding": first,
        "largest_growth": [
            {"point": name, "rel_l2_increase": float(g)}
            for g, name in sorted(growth, reverse=True)[:5]
        ],
        "position_edges": list(HIDDEN_POSITION_EDGES),
        "by_position_bucket": by_bucket.tolist(),
        "bucket_counts": np.bincount(bucket, minlength=num_buckets).tolist(),
        "trajectories": [dataset.trajectories[j].id for j in trajs],
        "by_trajectory": by_traj.tolist(),
    }
