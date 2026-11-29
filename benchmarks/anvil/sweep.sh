#!/bin/bash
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

# Usage: ANVIL_DIR=<anvil checkout> ANVIL_CONTROLLER=<host:port> \
#   [RECIPE=q38jax_qsa | Q38JAX_RECIPE=q38jax_moe.py] sweep.sh <worktree> [extra anvil args...]
# Runners cache recipe case objects by recipe source sha: stamp the recipe with the checkout's
# state so two worktrees never share a cached case (and its bound q38jax modules).
# DVFS P-state 7 matches the serving job's LIBTPU_INIT_ARGS; it is baked in at compile time and
# latches the runner, so every arm of an A/B must use the same setting.
set -euo pipefail
wt=$(cd "$1" && pwd); shift
state=$( { git -C "$wt" rev-parse HEAD; git -C "$wt" diff HEAD; \
           git -C "$wt" ls-files --others --exclude-standard | sort | xargs -r -I{} sha1sum "$wt/{}"; } \
         | sha1sum | cut -c1-16)
name=${Q38JAX_RECIPE:-${RECIPE:-q38jax_prefill}}
name=${name%.py}
recipe=$(mktemp "/tmp/$name.XXXXXX.py")
cp "$wt/benchmarks/anvil/$name.py" "$recipe"
# The args too: the runner also caches reference outputs per recipe, so --env arms must differ.
printf '\n# checkout %s state %s args %s\n' "$wt" "$state" "$*" >> "$recipe"
cd "${ANVIL_DIR:?set ANVIL_DIR to the anvil checkout}"
python3 -m anvil --controller "${ANVIL_CONTROLLER:?set ANVIL_CONTROLLER to host:port}" sweep create --script "$recipe" \
  --checkout "$wt" --roots src --topology tpu7x:2x2x1 --detach \
  --env "LIBTPU_INIT_ARGS=${Q38JAX_LIBTPU_ARGS---xla_tpu_dvfs_p_state=7}" "$@"
