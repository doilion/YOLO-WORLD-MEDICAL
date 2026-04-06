# Machine Profiles

Source the machine profile before launching distributed train/test jobs:

```bash
source scripts/machine/3090.env
cd "$YWM_ROOT"
./tools/dist_train.sh configs/ours/<config>.py "$YWM_GPUS_PER_NODE" --amp
```

```bash
source scripts/machine/2080.env
cd "$YWM_ROOT"
./tools/dist_test.sh configs/eval/<config>_eval.py <checkpoint> \
    "$YWM_GPUS_PER_NODE"
```

Always source the machine profile before running configs. If multiple dataset
roots are present on the same host, the runtime path resolver now fails fast
unless `TCT_NGC_ROOT` is explicitly set.

## Pseudo Split Note

The 2080 host already has the base TCT_NGC dataset under
`/root/commonfile/TCT_NGC`, but pseudo split annotations are not part of the
raw dataset. Before running pseudo configs on 2080, either:

1. Generate the split locally with
   `python tools/create_pseudo_novel_split.py --data-root "$TCT_NGC_ROOT"`, or
2. Copy the three generated JSON files into
   `"$TCT_NGC_ROOT/annotations"`.

The prompt JSON files under `data/text/tct_ngc_v3_*pseudo*.json` come from the
repository checkout and do not need a separate dataset sync.

## Freeze Workflow

Freeze a clean commit from a clean worktree instead of committing from a dirty
local tree:

```bash
git worktree add ../YOLO-World-Medical-freeze <freeze-commit>
cd ../YOLO-World-Medical-freeze
git checkout -b exp_freeze_20260328
git push origin exp_freeze_20260328
```

Then clone that branch or checkout that exact commit on the 2080 host. Do not
bootstrap the 2080 machine from the current dirty working tree.

## Bridge Configs

The 3090 bridge-family recipes are tracked as explicit configs:

- `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base_4gpu_bridge.py`
- `configs/ours/yolo_world_l_tct_ngc_v3_biomedclip_hierarchical_v2_pseudo_4gpu_bridge.py`
