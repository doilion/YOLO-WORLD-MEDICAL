#!/bin/bash
set -euo pipefail

cat >&2 <<'EOF'
eval_novel.sh is deprecated.

Use the machine profile plus tools/dist_test.sh instead:
  source scripts/machine/<machine>.env
  cd "$YWM_ROOT"
  ./tools/dist_test.sh <config> <checkpoint> "$YWM_GPUS_PER_NODE"
EOF

exit 1
