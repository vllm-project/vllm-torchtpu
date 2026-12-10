# inkling: gs://cloud-devkit/ckpt/hf/thinkingmachines/Inkling-NVFP4 on vllm-torchtpu

Supported: the `default` variant ([variants.py](variants.py)) with the plans in
[plans.py](plans.py), each pinned by a snapshot under `validation/plan_snapshots/`.

Experimental work lives in `experimental/`, which nothing outside it imports.
Select an experimental profile at launch, never with a new environment variable:

    vllm serve gs://cloud-devkit/ckpt/hf/thinkingmachines/Inkling-NVFP4 --additional-config '{"model_plan": {"profile": "<name>"}}'

Profiles are listed in `experimental/profiles.py`. Promote a profile by moving
its variant into `variants.py`, adding its plan to `plans.py` and committing the
plan's snapshot; `onboard check-model` must pass before review.
