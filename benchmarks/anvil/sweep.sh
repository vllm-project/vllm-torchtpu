#!/bin/bash
# Usage: [RECIPE=q38jax_qsa | Q38JAX_RECIPE=q38jax_moe.py] sweep.sh <worktree> [extra anvil args...]
# Runners cache recipe case objects by recipe source sha: stamp the recipe with the checkout's
# state so two worktrees never share a cached case (and its bound q38jax modules).
# DVFS P-state 7 matches the agentx job's LIBTPU_INIT_ARGS; it is baked in at compile time and
# latches the runner, so every arm of an A/B must use the same setting.
set -euo pipefail
wt=$(cd "$1" && pwd); shift
state=$( { git -C "$wt" rev-parse HEAD; git -C "$wt" diff HEAD; \
           git -C "$wt" ls-files --others --exclude-standard | sort | xargs -r -I{} sha1sum "$wt/{}"; } \
         | sha1sum | cut -c1-16)
name=${Q38JAX_RECIPE:-${RECIPE:-q38jax_prefill}}
name=${name%.py}
recipe=$(mktemp /tmp/$name.XXXXXX.py)
cp "$wt/benchmarks/anvil/$name.py" "$recipe"
# The args too: the runner also caches reference outputs per recipe, so --env arms must differ.
printf '\n# checkout %s state %s args %s\n' "$wt" "$state" "$*" >> "$recipe"
cd /home/junyanxu_google_com/nfs/code/tpu-perf-forge
python3 -m anvil --controller 172.27.0.4:50060 sweep create --script "$recipe" \
  --checkout "$wt" --roots src --topology tpu7x:2x2x1 --detach \
  --env "LIBTPU_INIT_ARGS=${Q38JAX_LIBTPU_ARGS---xla_tpu_dvfs_p_state=7}" "$@"
