# Multi-Server Runbook

## Security Note

- This tracked runbook uses placeholders only.
- Keep live hostnames, IPs, SSH keys, absolute paths, and the current
  frozen branch/hash in a private ops note instead of committing them.
- Do not replace placeholders in this file with production values.

## Current Topology

### 3090 development host

- Role: development machine and supporting-family worker
- Host label: local 3090 development machine
- Code root: `<LOCAL_CODE_ROOT>`
- Conda env: `<LOCAL_CONDA_ENV>`
- Default machine profile: `scripts/machine/3090.env`

### 2080 official worker A

- Role: official-family worker
- SSH target: `<OFFICIAL_WORKER_A_SSH>`
- Code root: `<OFFICIAL_CODE_ROOT>`
- Conda env: `<OFFICIAL_WORKER_A_CONDA_ENV>`
- Data root: `<OFFICIAL_DATA_ROOT>`

### 2080 official worker B

- Role: second official-family worker
- SSH target: `<OFFICIAL_WORKER_B_SSH>`
- Code root: `<OFFICIAL_CODE_ROOT>`
- Conda env: `<OFFICIAL_WORKER_B_CONDA_ENV>`
- Data root: `<OFFICIAL_DATA_ROOT>`

## Code Sync Rule

- Official-family workers must stay on the same frozen commit.
- Use a freeze branch name such as `exp_freeze_YYYYMMDD`.
- Record the live freeze branch and exact commit hash in a private freeze
  note or release ticket after each batch.
- Do not edit code directly on either 2080 worker.
- All code changes happen on the 3090 host first.
- If official workers use a bundle-backed `origin`, update the bundle and
  the worker remote together during sync.

## Family Rule

- `2080 official family` means experiments run on the 8x2080Ti workers
  with the same code version, data layout, and environment contract.
- `3090 family` means experiments run on the local 3090 host under a
  different hardware family.
- Do not mix `2080 official family` and `3090 family` into one
  `mean+-std`.
- Use `3090 family` for supporting evidence, bridge checks, analysis,
  and prototype work.

## Who Runs What

### 2080 official family

Use the 2080 workers for:

- official pseudo baseline runs
- official pseudo BiomedCLIP V2 runs
- smoke train on frozen configs
- formal base/novel evaluation jobs
- oracle and later formal evaluation jobs

Recommended split:

- worker A: first official job
- worker B: second official job, or the next seed of the same job

### 3090 family

Use the 3090 host for:

- code changes and config edits
- config sanity checks
- bridge validation
- error analysis and text-similarity analysis
- high-VRAM prototypes
- debug runs for unstable or heavy-augmentation configs
- supporting-family reruns

## Standard Session Setup

### On 3090

```bash
cd <LOCAL_CODE_ROOT>
source <LOCAL_CONDA_ACTIVATE> yolo-world
source scripts/machine/3090.env
git rev-parse --short HEAD
```

### On 2080 worker A

```bash
ssh -i <SSH_KEY> <OFFICIAL_WORKER_A_SSH>
cd <OFFICIAL_CODE_ROOT>
source <OFFICIAL_WORKER_A_ACTIVATE> yolo-world
source scripts/machine/2080.env
git rev-parse --short HEAD
```

### On 2080 worker B

```bash
ssh -i <SSH_KEY> <OFFICIAL_WORKER_B_SSH>
cd <OFFICIAL_CODE_ROOT>
source <OFFICIAL_WORKER_B_ACTIVATE> yolo-world
source scripts/machine/2080.env
git rev-parse --short HEAD
```

## Pseudo Split Requirement

Both 2080 workers should have:

- `<OFFICIAL_DATA_ROOT>/annotations/train_pseudo_base.json`
- `<OFFICIAL_DATA_ROOT>/annotations/test_pseudo_base.json`
- `<OFFICIAL_DATA_ROOT>/annotations/test_pseudo_novel.json`

If any file is missing, regenerate on that worker:

```bash
cd <OFFICIAL_CODE_ROOT>
python tools/create_pseudo_novel_split.py --data-root <OFFICIAL_DATA_ROOT>
```

## Current Working Arrangement

### Official-family jobs

- worker A: pseudo BiomedCLIP V2 line and later official seeds
- worker B: pseudo CLIP line or second official seed / oracle overflow

### Supporting-family jobs

- 3090 host: bridge, analysis, or 4-GPU support jobs

## Command Templates

### 2080 smoke train

```bash
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py 8 --amp \
  --work-dir work_dirs/smoke_yolo_world_l_tct_ngc_v3_pseudo_base
```

```bash
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_biomedclip.py 8 --amp \
  --work-dir work_dirs/smoke_yolo_world_l_tct_ngc_v3_pseudo_biomedclip
```

### 2080 official pseudo baseline

```bash
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py 8 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed3407_2080 \
  --cfg-options randomness.seed=3407
```

### 2080 official pseudo baseline (2-GPU seed template)

Use this when the next official seed is scheduled on a dual-GPU slice
instead of the full 8-GPU worker:

```bash
CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29502 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py 2 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080 \
  --cfg-options randomness.seed=<SEED>
```

The current `configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base.py`
effective training length is `max_epochs=70`; keep the same setting when
recording later official seeds.

### 2080 official Plain BiomedCLIP

The anchor baseline switched from HierarchicalBiomedCLIP V2 to Plain
BiomedCLIP + expanded text (see ROADMAP.md § 第 2 组当前状态).

```bash
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_biomedclip.py 8 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed3407_2080 \
  --cfg-options randomness.seed=3407
```

### 3090 support-family CLIP

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base_4gpu_bridge.py 4 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed3407_3090 \
  --cfg-options randomness.seed=3407
```

### 3090 support-family CLIP (2-GPU high-memory)

Use the dedicated 2-GPU bridge config on local 3090 when you want higher
per-GPU batch size, more dataloader workers, and LR scaling that follows
the effective-batch change.

```bash
CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29502 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_base_2gpu_bridge.py 2 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_3090 \
  --cfg-options randomness.seed=<SEED>
```

### 3090 support-family Plain BiomedCLIP (GPU 2,3)

Use this when CLIP is already running on GPU 0,1 and you want one
Plain BiomedCLIP support-family seed to run in parallel on GPU 2,3.

```bash
CUDA_VISIBLE_DEVICES=2,3 MASTER_PORT=29512 \
./tools/dist_train.sh configs/ours/yolo_world_l_tct_ngc_v3_pseudo_biomedclip.py 2 --amp \
  --work-dir work_dirs/yolo_world_l_tct_ngc_v3_pseudo_biomedclip_seed<SEED>_3090 \
  --cfg-options randomness.seed=<SEED> \
    train_dataloader.batch_size=24 \
    optim_wrapper.accumulative_counts=3 \
    optim_wrapper.optimizer.batch_size_per_gpu=24
```

**双 job 并行时的关键覆盖**（2026-04-08 实测教训）：当 GPU 0,1 上
已经有另一个 job 的 dataloader workers 在占用 CPU，请追加以下覆盖
避免 CPU 争抢导致 data_time 飙升 + GPU 进入 P8 休眠：

```
    train_dataloader.num_workers=4 \
    train_dataloader.pin_memory=False \
    val_dataloader.num_workers=2 \
    val_dataloader.pin_memory=False
```

### 2080 dual-GPU eval template

```bash
CUDA_VISIBLE_DEVICES=0,1 PORT=29503 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_base_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_clip_seed<SEED>_pseudo_base
```

```bash
CUDA_VISIBLE_DEVICES=0,1 PORT=29504 \
./tools/dist_test.sh configs/eval/yolo_world_l_tct_ngc_v3_pseudo_novel_eval.py \
  work_dirs/yolo_world_l_tct_ngc_v3_pseudo_base_seed<SEED>_2080/best_coco_bbox_mAP_epoch_XX.pth 2 \
  --work-dir work_dirs/eval_clip_seed<SEED>_pseudo_novel
```

## Checkpoint Policy

- Official and supporting-family long training configs keep
  `save_epoch_intervals = 1`.
- Regular checkpoints keep only the latest 3 via `max_keep_ckpts = 3`.
- Best weights stay enabled via `save_best = 'coco/bbox_mAP'`.
- Expect `best_coco_bbox_mAP_epoch_xx.pth` in formal experiment outputs.
- Bridge configs inherit the checkpoint policy from their base configs
  unless they explicitly override it.
- This policy applies to future runs only; do not rewrite historical
  `work_dirs`.

## Sync Workflow For New Frozen Batches

1. Edit and validate on 3090.
2. Create a new freeze branch, commit the batch, and record the live
   branch/hash in a private freeze note.
3. If official workers pull from a normal git remote, push the branch to
   that remote and fetch it on each worker.
4. If official workers use a bundle-backed `origin`, create and copy a
   new bundle:

```bash
git bundle create /tmp/<FREEZE_BRANCH>.bundle <FREEZE_BRANCH>
scp -i <SSH_KEY> /tmp/<FREEZE_BRANCH>.bundle \
  <OFFICIAL_WORKER_A_SSH>:<OFFICIAL_BUNDLE_PATH>
scp -i <SSH_KEY> /tmp/<FREEZE_BRANCH>.bundle \
  <OFFICIAL_WORKER_B_SSH>:<OFFICIAL_BUNDLE_PATH>
```

5. On each official worker using a bundle-backed `origin`, update the
   remote and move to the exact frozen branch:

```bash
cd <OFFICIAL_CODE_ROOT>
git remote set-url origin <OFFICIAL_BUNDLE_PATH>
git fetch origin
git checkout -B <FREEZE_BRANCH> origin/<FREEZE_BRANCH>
```

6. Confirm `git rev-parse --short HEAD` matches the recorded frozen hash
   on 3090 and on both official workers.
7. Verify the synced files before launching jobs:
   `docs/MULTI_SERVER_RUNBOOK.md`,
   `configs/ours/...max_keep_ckpts=3`,
   `save_best='coco/bbox_mAP'`.
8. For new experiment batches, start smoke train first.
9. Start official jobs only after smoke train passes.

## Logging And Status Checks

### Local 3090

```bash
ps -ef | grep bridge_eval_ | grep -v grep
nvidia-smi
```

### 2080 workers

```bash
ps -ef | grep bridge_eval_ | grep -v grep
nvidia-smi
```

### Read result tail

```bash
tail -n 50 work_dirs/<job>/<timestamp>.log
```

Look for:

- `bbox_mAP_copypaste: ...`
- `Epoch(test) [...]`
- `Load checkpoint from ...`

## Notes

- Do not use `eval_base.sh` or `eval_novel.sh`; both are deprecated.
- Use `tools/dist_train.sh` and `tools/dist_test.sh` only.
- Keep official workers boring and predictable.
- Use 3090 for fast iteration, not for the official mixed summary.
