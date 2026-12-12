# Qwen3.5 validation entries

One YAML file per serving configuration that Qwen3.5 changes are validated
against:

- `pNN-*.yaml`: five benchmark points of Qwen3.5-397B-A17B-FP8, each a
  prefill/decode disaggregated deployment.
  `pNN` is the point's number on the published throughput/interactivity curve,
  from p01 (lowest interactivity, highest throughput per dollar) to p12. The
  rest of the name is the decode layout, the
  prefill and decode replica counts (`4p3d`: four prefill and three decode
  replicas), the decode leg's `--max-num-seqs` (`capN`) and the benchmark
  concurrency (`cN`). The `t3` at the end of p12's name stands for the
  batch-1 host trims that its `decode_layout` lists.
- `gate-*.yaml`: the 1P1D accuracy gates, one per decode layout. Each runs
  its `arms` back to back and reports the `suite`.

## Reading a point entry

`record` holds the published result of the point: Mtok/$ and p90
interactivity (tokens per second per user). The record run used an earlier,
unreleased tree of this repository (the record tree), so `record` also
notes that tree's decode megakernel mode, which this tree does not have: run
the decode megakernel off here.

Each leg (`prefill`, `decode`) lists:

- `replicas` and `chips_per_replica` (one tpu7x host, 8 devices, per
  replica); `chips` is their total over both legs.
- `serve_args`: the `vllm serve` arguments the record run's leg used.
  `$MODEL` and `$SERVED_MODEL` are the model path and served name.
- `env`: the environment the leg set, limited to variables this package
  declares in `envs.py`. `$EXPERT_PLACEMENT_TABLE` is the path of the
  decode leg's expert placement table in this directory:
  `expert_placement_dp8_ep8.json` for the DP4 x TP2 point, a permutation of
  the 512 experts over its 8 expert-parallel ranks (64 per rank, no copies),
  and `expert_placement_tp8_ep8_agentx_corr_c32.json` for the TP8 points,
  68 slots per rank (64 experts and 4 copies).
  Per-pod wiring (ports, hosts, engine ids, cache directories) is
  deployment-specific and not recorded.
- `additional_config`: the `--additional-config` JSON for the leg. The
  `qwen3_5` section holds Qwen3.5 settings (`settings.py`); other sections
  belong to shared subsystems.

The decode legs run MTP with synthetic rejection sampling at a fixed
acceptance length of 3.39 (`--speculative-config`), the acceptance length the
benchmark fixes for this model, so the `record` numbers are at
that acceptance length. The gates use real rejection sampling and report the
real acceptance length.

The record tree's environment variables are being turned into settings,
rules or `additional_config` options change by change, and each change that
turns one that the points use into a setting or section updates the entries.
A value that this tree cannot run yet is kept as the record run used it and
listed under `not_yet_supported`, per leg, with what it needs: a capability
this tree lacks or a file it does not ship; the change that adds the
capability removes it from that list. The entry tests
check that this tree's `envs.py` accepts every other environment value.
The record run's TP8 + DCP4 decode legs passed no `--kv-cache-memory-bytes`:
they took their KV cache size from a budget the record tree's config hook
calibrated with fused EP MoE v3, 42,509,364,992 B on every TP8 decode leg.
Their `serve_args` pass that size, as p01's decode leg passes its own, so an
entry run keeps the measured KV cache size; it is the one value in
`serve_args` that the record run did not pass.

## Reading a gate entry

`legs` derive from the point named in `base_point`, with one replica each and
the listed `serve_args_override`. `arms` differ only in `additional_config`;
the changes that add the FP8 trade-off settings add them to `tradeoffs_on`.
`references` are earlier gates at the same layout (GSM8K strict-match, 1,319
samples, thinking on), with the tree each ran described in words.
