# ernie_55_flash: gs://cloud-devkit/ckpt/hf/baidu/ERNIE-5.5-Flash-Preview on vllm-torchtpu

Supported: the `default` variant ([variants.py](variants.py)) with the plans in
[plans.py](plans.py), each pinned by a snapshot under `validation/plan_snapshots/`.

Experimental work lives in `experimental/`, which nothing outside it imports.
Select an experimental profile at launch, never with a new environment variable:

    vllm serve gs://cloud-devkit/ckpt/hf/baidu/ERNIE-5.5-Flash-Preview --additional-config '{"model_plan": {"profile": "<name>"}}'

Profiles are listed in `experimental/profiles.py`. Promote a profile by moving
its variant into `variants.py`, adding its plan to `plans.py` and committing the
plan's snapshot; `onboard check-model` must pass before review.
