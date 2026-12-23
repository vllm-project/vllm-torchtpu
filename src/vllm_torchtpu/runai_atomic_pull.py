# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
"""Publish each config/tokenizer file pulled from object storage whole.

Every API server process pulls the model's small files into one shared
directory, in place, so a process could parse a config.json another was still
writing and die at startup (seen with 16 API servers).

Installed by the general plugin rather than the patch registry: a process pulls
in ``ModelConfig.__post_init__``, before platform activation, and the registry's
import stage must not load vLLM.
"""

import functools
import os
import tempfile


def install() -> None:
    from vllm.transformers_utils.runai_utils import ObjectStorageModel

    if getattr(ObjectStorageModel, "_tpu_atomic_pull_patch", False):
        return
    pull_files = ObjectStorageModel.pull_files

    @functools.wraps(pull_files)
    def pull_files_atomically(self, *args, **kwargs) -> None:
        shared = self.dir
        with tempfile.TemporaryDirectory(dir=os.path.dirname(shared)) as own:
            self.dir = own
            try:
                pull_files(self, *args, **kwargs)
            finally:
                self.dir = shared
            for root, _, names in os.walk(own):
                target = os.path.join(shared, os.path.relpath(root, own))
                os.makedirs(target, exist_ok=True)
                for name in names:
                    os.replace(os.path.join(root, name), os.path.join(target, name))

    ObjectStorageModel.pull_files = pull_files_atomically
    ObjectStorageModel._tpu_atomic_pull_patch = True
