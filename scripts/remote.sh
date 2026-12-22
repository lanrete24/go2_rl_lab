#!/usr/bin/env bash
# Dual-machine workflow helper: sync code to remote RTX 3080 Linux, launch headless training,
# forward TensorBoard, and pull ONLY needed checkpoints/ONNX back to WSL2 (saves local D: disk space).
#
# First-time setup: create `.env.remote` in project root (git-ignored):
#   REMOTE_HOST=my-3080            # SSH host alias from ~/.ssh/config
#   REMOTE_DIR=~/go2_rl_lab        # Project directory on remote Linux
#   REMOTE_PYTHON=~/anaconda3/envs/go2_rl/bin/python

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT_DIR/.env.remote"

if [ -f "$ENV_FILE" ]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

REMOTE_HOST="${REMOTE_HOST:-}"
REMOTE_DIR="${REMOTE_DIR:-~/go2_rl_lab}"
REMOTE_PYTHON="${REMOTE_PYTHON:-python}"

usage() {
  cat <<'EOF'
Usage: ./scripts/remote.sh <command> [args...]

Commands:
  sync                                  Rsync code & configs to remote 3080 (excludes runs/, *.pt, *.onnx)
  train [exp_name] [num_envs] [iters] [config]  Sync and start headless training on remote (default: go2_velocity 4096 500 configs/go2_velocity.yaml)
  tb [local_port]                       SSH tunnel remote TensorBoard to http://localhost:<port> (default: 6006)
  pull <exp_name> [file]                Pull only config.yaml + specified file (default: policy.onnx) to save WSL2 disk
  status                                Check remote GPU utilization (nvidia-smi)
EOF
}

require_host() {
  if [ -z "$REMOTE_HOST" ]; then
    echo "ERROR: REMOTE_HOST is not set. Create $ENV_FILE with:"
    echo "  REMOTE_HOST=<ssh-host-alias>"
    echo "  REMOTE_DIR=~/go2_rl_lab"
    echo "  REMOTE_PYTHON=~/anaconda3/envs/go2_rl/bin/python"
    exit 1
  fi
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  sync)
    require_host
    ssh "$REMOTE_HOST" "mkdir -p ${REMOTE_DIR}"
    rsync -avz --delete \
      --exclude '.git/' \
      --exclude 'runs/' \
      --exclude 'logs/' \
      --exclude '__pycache__/' \
      --exclude '*.pt' \
      --exclude '*.onnx' \
      --exclude '.env' \
      --exclude '.env.remote' \
      "$ROOT_DIR/" "${REMOTE_HOST}:${REMOTE_DIR}/"
    echo "Synced code to ${REMOTE_HOST}:${REMOTE_DIR}"
    ;;

  train)
    require_host
    exp_name="${1:-go2_velocity}"
    num_envs="${2:-4096}"
    max_iters="${3:-500}"
    cfg_path="${4:-configs/go2_velocity.yaml}"
    "$0" sync
    ssh "$REMOTE_HOST" "cd ${REMOTE_DIR} && ${REMOTE_PYTHON} scripts/train.py --config ${cfg_path} --exp-name ${exp_name} --num-envs ${num_envs} --max-iterations ${max_iters} --export-onnx"
    ;;

  tb)
    require_host
    port="${1:-6006}"
    echo "Forwarding remote TensorBoard to http://localhost:${port} (Ctrl+C to stop)"
    ssh -L "${port}:localhost:6006" "$REMOTE_HOST" "cd ${REMOTE_DIR} && $(dirname "$REMOTE_PYTHON")/tensorboard --logdir runs --port 6006 --bind_all"
    ;;

  pull)
    require_host
    exp_name="${1:-}"
    target_file="${2:-policy.onnx}"
    if [ -z "$exp_name" ]; then
      echo "Usage: ./scripts/remote.sh pull <exp_name> [filename, e.g. policy.onnx or model_300.pt]"
      exit 1
    fi
    mkdir -p "$ROOT_DIR/runs/$exp_name"
    rsync -avz "${REMOTE_HOST}:${REMOTE_DIR}/runs/${exp_name}/config.yaml" "$ROOT_DIR/runs/${exp_name}/" || true
    rsync -avz "${REMOTE_HOST}:${REMOTE_DIR}/runs/${exp_name}/${target_file}" "$ROOT_DIR/runs/${exp_name}/"
    echo "Pulled runs/${exp_name}/${target_file}"
    ;;

  status)
    require_host
    ssh "$REMOTE_HOST" "nvidia-smi"
    ;;

  *)
    usage
    ;;
esac
