# Qwen3.5 InferenceX AgentX submission points

Three benchmark points of Qwen3.5-397B-A17B-FP8 in the InferenceX AgentX
submission, each a prefill/decode disaggregated deployment: p05, p10 and p12.
They run the TP8 + DCP4 legs of point 8 at other replica counts and decode
batch caps. Points 1 and 8 belong to the submission too, but they live in
`src/vllm_torchtpu/models/qwen3_5/validation/`, the production list, because
the 1P1D accuracy gates there run their legs. The tests in
`tests/models/qwen3_5` check every entry against this tree; nothing in the
tree renders an entry into commands.

`pNN` is the point's number on the published throughput/interactivity curve,
from p01 (lowest interactivity, highest throughput per dollar) to p12. The
rest of the name is the decode layout, the prefill and decode replica counts
(`3p5d`: three prefill and five decode replicas), the decode leg's
`--max-num-seqs` (`capN`) and the benchmark concurrency (`cN`). The `t3` at
the end of p12's name stands for the batch-1 host trims of its record run,
which its `record.host_trims` lists per leg, each with what it does and what
runs it. The record tree turned them on with environment variables this tree
does not declare.

## Reading an entry

Each entry is derived from p08: it names `base_point: 8`, and each leg lists
only its `replicas` and a `serve_args_override` (a flag and the value that
replaces the base leg's). Everything else, `not_yet_supported` included, is
p08's, so a change to those legs edits p08 only. A leg value that differs per
point would be an override too. `record`, `concurrency` and `chips` are the
point's own: `record` holds its published Mtok/$ and p90 interactivity, and
the decode megakernel mode of the record tree, the earlier tree of this
repository the record run used.

The validation README (`src/vllm_torchtpu/models/qwen3_5/validation/README.md`)
describes p08's legs, the values this tree cannot run yet, and the GDN state
arguments that differ from the record runs. It also says how to launch an
entry: for one of these points, take p08's legs and apply the point's
`replicas` and `serve_args_override`.
