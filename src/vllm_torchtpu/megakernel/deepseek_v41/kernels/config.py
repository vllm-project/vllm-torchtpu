# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash model structure, per-layer roles and the one-host TP8 layout.

``Config()`` is the released checkpoint (``DeepseekV41ForCausalLM``);
``Config.from_hf`` parses and validates a Hugging Face ``config.json``, and
``Config.reduced()`` keeps every layer role and cache format at small widths.
"""

import enum
import json
import math
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np


class Candidates(enum.Enum):
    NONE = "none"
    PUBLISH = "publish"  # scores every record and publishes the best blocks
    CONSUME = "consume"  # scores only the published blocks


@dataclass(frozen=True)
class LayerSpec:
    """What one backbone layer computes and which shared state it reads.

    ``kv_source`` owns the compressed records and index keys this layer reads;
    ``index_source`` produced the top-k this layer attends (itself when it
    runs an indexer). Both are None for SWA-only layers.
    """

    layer: int
    compress_ratio: int
    kv_source: int | None
    index_source: int | None
    candidates: Candidates
    engram: bool
    dspark_feature: bool

    @property
    def owns_compressor(self) -> bool:
        return self.kv_source == self.layer

    @property
    def runs_indexer(self) -> bool:
        return self.index_source == self.layer

    @property
    def compressed_rope(self) -> bool:
        """Theta ``compress_rope_theta`` with YaRN, else ``rope_theta`` plain."""
        return self.compress_ratio > 0


@dataclass(frozen=True)
class EngramLayout:
    """Hash buckets of one model's Engram tables.

    Column ``c = (n - 2) * heads + h`` hashes the n-gram for head ``h`` into
    rows ``[offsets[l][c], offsets[l][c] + primes[l][c])`` of layer ``l``'s
    table. Primes are drawn in order and never reused.
    """

    layers: tuple[int, ...]
    primes: tuple[tuple[int, ...], ...]
    offsets: tuple[tuple[int, ...], ...]
    multipliers: tuple[tuple[int, ...], ...]

    @property
    def num_embeddings(self) -> tuple[int, ...]:
        return tuple(sum(p) for p in self.primes)


@dataclass(frozen=True)
class Layout:
    """The one-host TP8 layout: rank ``2 * chip + core``, chip ``x + 2 * y``.

    Attention projections are TP by output group (one group per rank), the
    shared expert splits its intermediate, routed experts are EP (whole
    experts) or ETP (columns of the padded intermediate), the LM head splits
    the vocab and the Engram tables split by head. The rest is replicated.
    """

    ranks: int
    heads: int
    experts: int
    expert_columns: int
    shared_columns: int
    vocab_rows: int
    engram_heads: int

    def device(self, rank: int) -> tuple[int, int, int]:
        """``(x, y, core)`` of ``rank`` on the 2x2 chips of one host."""
        chip, core = divmod(rank, 2)
        return chip % 2, chip // 2, core


@dataclass(frozen=True)
class Config:
    hidden: int = 5120
    vocab: int = 129280
    layers: int = 40
    heads: int = 64
    head_dim: int = 512
    rope_dim: int = 64
    q_rank: int = 1280
    o_groups: int = 8
    o_rank: int = 1024
    eps: float = 1e-20
    swiglu_limit: float = 10.0
    max_position: int = 1048576
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_factor: float = 16.0
    rope_original: int = 65536
    beta_fast: int = 32
    beta_slow: int = 1
    experts: int = 384
    top_k: int = 6
    expert_hidden: int = 2304
    routed_scale: float = 1.5
    window: int = 128
    compress_ratios: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20
    kv_sources: tuple[int, ...] = (2, 8, 14, 20)
    index_sources: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source: int = 20
    candidate_blocks: int = 2048
    candidate_block_size: int = 8
    hc: int = 4
    sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layers: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_ngram: int = 4
    engram_vocab: int = 16000000
    engram_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token: int = 2
    engram_compressed_vocab: int = 99092
    dspark_block: int = 5
    dspark_targets: tuple[int, ...] = (37, 38, 39)
    block: int = 32  # checkpoint FP8 blocks (32x32) and MXFP4 blocks (32 along K)
    fp4_block: int = 512  # stock routed-expert FP4 scale blocks along K
    ranks: int = 8

    def __post_init__(self):
        self._validate()

    @classmethod
    def from_hf(cls, config: dict, **overrides) -> "Config":
        """Parse ``config.json`` (top level or ``text_config``)."""
        quant = config.get("quantization_config", {})
        c = config.get("text_config", config)
        expected = {
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "hidden_act": "silu",
            "num_key_value_heads": 1,
            "n_shared_experts": 1,
            "tie_word_embeddings": False,
        }
        if quant:
            expected_quant = {
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            }
            for key, value in expected_quant.items():
                if quant.get(key) != value:
                    raise ValueError(f"quantization_config.{key} must be {value!r}")
        for key, value in expected.items():
            if c.get(key, value) != value:
                raise ValueError(f"{key}={c[key]!r} is not supported, need {value!r}")
        scaling = c["rope_scaling"]
        if scaling.get("rope_type", scaling.get("type")) != "yarn":
            raise ValueError("compressed layers need YaRN rope_scaling")
        layers = c["num_hidden_layers"]
        parsed = cls(
            hidden=c["hidden_size"],
            vocab=c["vocab_size"],
            layers=layers,
            heads=c["num_attention_heads"],
            head_dim=c["head_dim"],
            rope_dim=c["qk_rope_head_dim"],
            q_rank=c["q_lora_rank"],
            o_groups=c["o_groups"],
            o_rank=c["o_lora_rank"],
            eps=c["rms_norm_eps"],
            swiglu_limit=c["swiglu_limit"],
            max_position=c["max_position_embeddings"],
            rope_theta=float(c["rope_theta"]),
            compress_rope_theta=float(c["compress_rope_theta"]),
            rope_factor=float(scaling["factor"]),
            rope_original=scaling["original_max_position_embeddings"],
            beta_fast=scaling["beta_fast"],
            beta_slow=scaling["beta_slow"],
            experts=c["n_routed_experts"],
            top_k=c["num_experts_per_tok"],
            expert_hidden=c["moe_intermediate_size"],
            routed_scale=c["routed_scaling_factor"],
            window=c["sliding_window"],
            compress_ratios=tuple(c["compress_ratios"][:layers]),
            kv_sources=tuple(c["kv_source_layer_ids"]),
            index_sources=tuple(c["index_source_layer_ids"]),
            index_heads=c["index_n_heads"],
            index_head_dim=c["index_head_dim"],
            index_topk=c["index_topk"],
            candidate_source=c["candidate_source_layer_id"],
            candidate_blocks=c["candidate_topk_blocks"],
            candidate_block_size=c["candidate_block_size"],
            hc=c["hc_mult"],
            sinkhorn_iters=c["hc_sinkhorn_iters"],
            hc_eps=c["hc_eps"],
            engram_layers=tuple(c["engram_layer_ids"]),
            engram_num_embeddings=tuple(c["engram_num_embeddings"]),
            engram_ngram=c["engram_max_ngram_size"],
            engram_vocab=c["engram_vocab_size"],
            engram_heads=c["engram_n_heads"],
            engram_head_dim=c["engram_head_dim"],
            engram_pad_token=c["engram_pad_token_id"],
            engram_compressed_vocab=c["engram_compressed_vocab_size"],
            dspark_block=c["dspark_block_size"],
            dspark_targets=tuple(c["dspark_target_layer_ids"]),
        )
        return replace(parsed, **overrides) if overrides else parsed

    @classmethod
    def from_checkpoint(cls, directory: str | Path, **overrides) -> "Config":
        raw = json.loads((Path(directory) / "config.json").read_text())
        return cls.from_hf(raw, **overrides)

    @classmethod
    def reduced(cls, **overrides) -> "Config":
        """Every layer role, cache format and the mesh at small widths.

        Head and index-key widths stay at 512 and 128, the record and page
        formats' widths; the expert intermediate (576) pads to whole FP4
        blocks with a partial last block, as 2304 does. Table sizes are
        derived from the reduced bucket start.
        """
        small: dict[str, Any] = dict(
            hidden=512,
            vocab=1024,
            heads=16,
            q_rank=128,
            o_rank=64,
            max_position=8192,
            experts=16,
            expert_hidden=576,
            index_heads=4,
            index_topk=32,
            candidate_blocks=16,
            engram_vocab=64,
            engram_head_dim=64,
            engram_compressed_vocab=700,
        )
        small.update(overrides)
        small.setdefault("engram_num_embeddings", ())
        base = replace(cls(), **small)
        if base.engram_num_embeddings:
            return base
        return replace(base, engram_num_embeddings=base.engram.num_embeddings)

    def _validate(self) -> None:
        def require(condition: bool, message: str) -> None:
            if not condition:
                raise ValueError(f"DeepSeek-V4.1 config: {message}")

        require(len(self.compress_ratios) == self.layers, "one ratio per layer")
        require(set(self.compress_ratios) <= {0, 1, 2}, "ratios must be 0, 1 or 2")
        require(self.rope_dim % 2 == 0 and self.rope_dim <= self.head_dim, "rope")
        require(self.heads % self.o_groups == 0, "heads split into o_groups")
        block = self.block
        for name in ("hidden", "q_rank", "head_dim", "expert_hidden", "o_rank"):
            require(getattr(self, name) % block == 0, f"{name} % {block}")
        require(self.index_head_dim % block == 0, "index_head_dim % block")
        require(self.engram_head_dim % block == 0, "engram_head_dim % block")
        require(self.hidden % self.fp4_block == 0, "hidden % fp4_block")
        require(self.hc == 4, "the stock mHC boundary mixes 4 copies")
        for source in self.kv_sources:
            require(self.compress_ratios[source] > 0, f"KV source {source} ratio")
        for layer, ratio in enumerate(self.compress_ratios):
            if ratio:
                sources = [s for s in self.kv_sources if s <= layer]
                require(bool(sources), f"layer {layer} has no KV source at or below")
                require(
                    self.compress_ratios[max(sources)] == ratio,
                    f"layer {layer} ratio differs from its KV source",
                )
                indexers = [s for s in self.index_sources if s <= layer]
                require(bool(indexers), f"layer {layer} has no index source")
                require(
                    self.compress_ratios[max(indexers)] == ratio,
                    f"layer {layer} ratio differs from its index source",
                )
        require(
            set(self.kv_sources) <= set(self.index_sources),
            "every KV source runs an indexer",
        )
        if self.candidate_source >= 0:
            require(
                self.candidate_source in self.index_sources,
                "candidate source runs an indexer",
            )
        require(self.engram_ngram >= 2, "Engram needs 2-grams at least")
        if self.engram_num_embeddings:
            require(
                len(self.engram_num_embeddings) == len(self.engram_layers),
                "one Engram table per Engram layer",
            )
        require(self.ranks % 2 == 0, "ranks are chips x 2 TensorCores")

    @property
    def mix(self) -> int:
        """mHC mix logits per sublayer: pre (hc), post (hc) and comb (hc x hc)."""
        return (2 + self.hc) * self.hc

    @property
    def heads_per_group(self) -> int:
        return self.heads // self.o_groups

    @property
    def verify_rows(self) -> int:
        """Rows per request in a DSpark verify step: bonus token plus drafts."""
        return self.dspark_block + 1

    @property
    def w2_block(self) -> int:
        """Stock FP4 block of the expert down projection's contraction."""
        return min(self.fp4_block, self.expert_hidden)

    @property
    def expert_padded(self) -> int:
        """Stock expert intermediate: whole ``w2_block`` blocks, 128-aligned."""
        align = math.lcm(128, self.w2_block)
        return -(-self.expert_hidden // align) * align

    @property
    def engram_columns(self) -> int:
        return (self.engram_ngram - 1) * self.engram_heads

    @cached_property
    def layer_specs(self) -> tuple[LayerSpec, ...]:
        specs = []
        for layer, ratio in enumerate(self.compress_ratios):
            kv_source = index_source = None
            candidates = Candidates.NONE
            if ratio:
                kv_source = max(s for s in self.kv_sources if s <= layer)
                index_source = max(s for s in self.index_sources if s <= layer)
                if layer == index_source and layer == self.candidate_source:
                    candidates = Candidates.PUBLISH
                elif layer == index_source and 0 <= self.candidate_source < layer:
                    candidates = Candidates.CONSUME
            specs.append(
                LayerSpec(
                    layer=layer,
                    compress_ratio=ratio,
                    kv_source=kv_source,
                    index_source=index_source,
                    candidates=candidates,
                    engram=layer in self.engram_layers,
                    dspark_feature=layer in self.dspark_targets,
                )
            )
        return tuple(specs)

    @cached_property
    def engram(self) -> EngramLayout:
        """The reference's prime buckets, offsets and odd hash multipliers."""
        seen: set[int] = set()
        primes, offsets, multipliers = [], [], []
        bound = max(1, (np.iinfo(np.int64).max // self.engram_compressed_vocab) // 2)
        for layer in self.engram_layers:
            layer_primes = []
            for _ in range(self.engram_ngram - 1):
                current = self.engram_vocab - 1
                for _ in range(self.engram_heads):
                    current = _next_prime(current, seen)
                    seen.add(current)
                    layer_primes.append(current)
            primes.append(tuple(layer_primes))
            offsets.append(tuple(int(o) for o in np.cumsum([0, *layer_primes[:-1]])))
            values = np.random.default_rng(10007 * layer).integers(
                low=0, high=bound, size=(self.engram_ngram,), dtype=np.int64
            )
            multipliers.append(tuple(int(v) * 2 + 1 for v in values))
        layout = EngramLayout(
            layers=self.engram_layers,
            primes=tuple(primes),
            offsets=tuple(offsets),
            multipliers=tuple(multipliers),
        )
        if self.engram_num_embeddings and (
            layout.num_embeddings != self.engram_num_embeddings
        ):
            raise ValueError(
                f"Engram prime buckets sum to {layout.num_embeddings}, config "
                f"says {self.engram_num_embeddings}"
            )
        return layout

    @cached_property
    def layout(self) -> Layout:
        ranks = self.ranks
        if self.o_groups != ranks:
            raise ValueError(
                f"the TP8 layout puts one of {self.o_groups} groups per rank"
            )
        for name, value in (
            ("experts", self.experts),
            ("expert_padded", self.expert_padded),
            ("expert_hidden", self.expert_hidden),
            ("vocab", self.vocab),
            ("engram_heads", self.engram_heads),
        ):
            if value % ranks:
                raise ValueError(f"the TP8 layout splits {name}={value} over {ranks}")
        return Layout(
            ranks=ranks,
            heads=self.heads // ranks,
            experts=self.experts // ranks,
            expert_columns=self.expert_padded // ranks,
            shared_columns=self.expert_hidden // ranks,
            vocab_rows=self.vocab // ranks,
            engram_heads=self.engram_heads // ranks,
        )


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24."""
    if n < 2:
        return False
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in bases:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_prime(start: int, seen: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen:
        candidate += 1
    return candidate
