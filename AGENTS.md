# AGENTS.md
# Guidance for agentic coding in this repository.

## Scope
- Main project: YOLO-World Medical Cell Detection (root project).
- Upstream code lives in `third_party/mmyolo` with its own tooling.
- No Cursor rules in `.cursor/rules/` or `.cursorrules`.
- No Copilot instructions in `.github/copilot-instructions.md`.

## Build / Train / Test Commands
These commands are documented in `README.md` and `CLAUDE.md`.

### Training
- Distributed (8 GPU, AMP):
  - `./tools/dist_train.sh configs/ours/<config>.py 8 --amp`
- Single GPU (debug):
  - `python tools/train.py --config configs/ours/<config>.py --work-dir work_dirs/debug`
- Resume training:
  - `./tools/dist_train.sh configs/ours/<config>.py 8 --amp --resume`

### Evaluation / Testing
- Distributed eval:
  - `./tools/dist_test.sh configs/eval/<config>_eval.py work_dirs/<exp>/epoch_X.pth 8`
- Single GPU eval:
  - `python tools/test.py <config> <checkpoint>`
- Base/Novel split eval:
  - `./tools/dist_test.sh configs/eval/..._base_eval.py <ckpt> 8`
  - `./tools/dist_test.sh configs/eval/..._novel_eval.py <ckpt> 8`

### Config validation
- Validate config syntax:
  - `python -c "from mmengine.config import Config; c=Config.fromfile('configs/ours/<config>.py'); print('OK')"`

### Lint / Format
- Pre-commit hooks (from upstream MMYOLO config):
  - `pre-commit run --all-files`
- Flake8 (explicit command in repo):
  - `flake8 yolo_world/ --max-line-length=79`

### Tests (MMYOLO upstream)
Tests live under `third_party/mmyolo/tests` and use `third_party/mmyolo/pytest.ini`.

- Run all tests (from `third_party/mmyolo`):
  - `pytest tests`
- Run a single test file (from `third_party/mmyolo`):
  - `pytest tests/test_datasets/test_yolov5_coco.py`

## Code Style Guidelines
Use existing conventions observed in `yolo_world/` and upstream MMYOLO configs.

### Formatting
- Indentation: 4 spaces.
- Line length: 79 (from `third_party/mmyolo/setup.cfg` and flake8 usage).
- Formatter: YAPF (`third_party/mmyolo/setup.cfg`).
- Sorting imports: isort (`third_party/mmyolo/setup.cfg`).

### Imports
- Use explicit imports (avoid `import *`).
- Keep imports grouped by standard library, third-party, local.
- Follow isort config:
  - `known_first_party = mmyolo`
  - `default_section = THIRDPARTY`
- Typical import order seen in `yolo_world/models/*`:
  - `from typing import ...`
  - `import torch` / `import torch.nn as nn`
  - `from mmdet...` / `from mmyolo...`

### Typing
- Type hints are used in core modules.
- Common types: `Tensor`, `List`, `Tuple`, `OptSampleList`, `SampleList`.
- Prefer precise typing for inputs/outputs of `forward`, `loss`, `predict`.

### Naming Conventions
- Classes: `PascalCase` (e.g., `YOLOWorldDetector`).
- Functions/variables: `snake_case`.
- Constants: `UPPER_SNAKE_CASE`.
- Config filenames: follow repo naming rules in `CLAUDE.md`:
  - `yolo_world_l_tct_ngc_v{1,2,3}_{encoder}_{feature}.py`

### Docstrings and Comments
- Docstrings are used for public methods; bilingual (Chinese/English) appears in code.
- Keep docstrings concise and describe inputs/outputs.
- Add comments only when logic is non-obvious.

### Error Handling
- Use explicit exceptions (e.g., `TypeError`) for invalid inputs.
- Optional dependencies are guarded with `try/except ImportError` and a warning message.
- Avoid bare `except` blocks.

### Torch / MMEngine Patterns
- Modules inherit from `BaseModule` and use `@MODELS.register_module()`.
- Freeze modules via `requires_grad = False` and `module.eval()`.
- Use `with torch.no_grad()` when computing frozen features.

## Project-Specific Notes
- The main detector is `yolo_world/models/detectors/yolo_world.py`.
- Text backbones are in `yolo_world/models/backbones/mm_backbone.py`.
- Dataset configs live in `configs/ours/` and eval configs in `configs/eval/`.
- COCO category IDs start at 1; internal indices start at 0 (see `CLAUDE.md`).

## Practical Tips for Agents
- Prefer editing files under `yolo_world/` and `configs/` unless working on upstream.
- If touching `third_party/mmyolo`, follow its formatting and test rules.
- Use the config validation command before running long training jobs.
- Large training/test runs require GPUs and datasets mounted at `/root/datasets/...`.

## Known Tooling Locations
- Pre-commit config: `third_party/mmyolo/.pre-commit-config.yaml`.
- Style config: `third_party/mmyolo/setup.cfg`.
- Pytest config: `third_party/mmyolo/pytest.ini`.
- Project commands: `README.md` and `CLAUDE.md`.
