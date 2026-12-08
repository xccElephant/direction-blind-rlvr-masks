#!/usr/bin/env bash
# Third wave: GRPO from the function-preserving rotated/permuted checkpoint
# (make_rotated_model.py; layer 20 Rotate+Permute, layer 25 Rotate), true and shuffled
# rewards. Same recipe as the main arms, 50 steps, snapshots at 10/25/50.
# Usage: bash launch_rotated.sh <run-name> <gpu>   (run from repo root)
[ -n "${RL_ENV_SCRIPT:-}" ] && source "$RL_ENV_SCRIPT"
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

DELTA_ROOT="${RL_DELTA_ROOT:-deltas/minicpm5_2b}"
ROTATED="${RL_ROTATED_MODEL_DIR:-merged/rotated_l20rp_l25r}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

launch() {
    local gpu=$1 name=$2
    shift 2
    CUDA_VISIBLE_DEVICES=$gpu setsid nohup python grpo_shuffled.py "$@" \
        --out "logs/${name}.json" --delta-dir "$DELTA_ROOT/$name" \
        > "logs/${name}.log" 2>&1 < /dev/null &
    disown
    echo "launched $name on GPU $gpu (pid $!)"
}

ARGS=(--model "$ROTATED" --beta2 0.999 --lr 1e-6 --steps 50 --prompts-per-step 6 --group-size 8
      --max-new-tokens 576 --micro-batch 4 --eval-every 10 --save-delta-steps 10,25,50)

case "$1" in
    rot_true_seed0)     launch "$2" rot_true_seed0 "${ARGS[@]}" --seed 0 ;;
    rot_true_seed1)     launch "$2" rot_true_seed1 "${ARGS[@]}" --seed 1 ;;
    rot_shuffled_seed0) launch "$2" rot_shuffled_seed0 "${ARGS[@]}" --seed 0 --shuffle-rewards ;;
    rot_shuffled_seed1) launch "$2" rot_shuffled_seed1 "${ARGS[@]}" --seed 1 --shuffle-rewards ;;
    *) echo "unknown run $1"; exit 1 ;;
esac
