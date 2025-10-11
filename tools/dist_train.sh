# #!/usr/bin/env bash

# CONFIG=$1
# GPUS=$2
# NNODES=${NNODES:-1}
# NODE_RANK=${NODE_RANK:-0}
# PORT=${MASTER_PORT:-29500}
# MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

# PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
# python -m torch.distributed.launch \
#     --nnodes=$NNODES \
#     --node_rank=$NODE_RANK \
#     --master_addr=$MASTER_ADDR \
#     --nproc_per_node=$GPUS \
#     --master_port=$PORT \
#     $(dirname "$0")/train.py \
#     --config $CONFIG \
#     --launcher pytorch ${@:3}


#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:? "Usage: $0 <config.py> <gpus_per_node> [extra-args...]"}
GPUS=${2:? "Usage: $0 <config.py> <gpus_per_node> [extra-args...]"}
shift 2

# -------- 多机相关环境（单机也适用）---------
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29500}

# -------- 诊断/稳定性（可以长期保留）---------
export NCCL_ASYNC_ERROR_HANDLING=1
# 调试时再打开下面两行；稳定训练时建议关闭以减少日志和开销
# export NCCL_DEBUG=INFO
# export TORCH_DISTRIBUTED_DEBUG=DETAIL

# 有些集群需要指定网卡；不需要就注释掉
# export NCCL_SOCKET_IFNAME=eth0
# export NCCL_IB_DISABLE=1   # 没有 IB 时可打开

# -------- Python 路径 --------
export PYTHONPATH="$(dirname $0)/..":${PYTHONPATH:-}

# -------- 启动 --------
torchrun \
  --nproc_per_node="${GPUS}" \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --rdzv_backend=c10d \
  --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  "$(dirname "$0")/train.py" \
    --config "$CONFIG" \
    --launcher pytorch \
    "$@"