#!/usr/bin/env bash
# Four arms of the zero-signal control: real vs. within-group shuffled rewards, two seeds each.
# Usage: bash launch_runs.sh   (run from repo root)
[ -n "${RL_ENV_SCRIPT:-}" ] && source "$RL_ENV_SCRIPT"
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

DELTA_ROOT="${RL_DELTA_ROOT:-deltas/minicpm5_2b}"
COMMON_ARGS=(--beta2 0.999 --lr 1e-6 --steps 100 --prompts-per-step 6 --group-size 8
             --max-new-tokens 576 --micro-batch 4 --eval-every 10
             --save-delta-steps 10,25,50,100)

launch() {
    local gpu=$1 name=$2 seed=$3
    shift 3
    CUDA_VISIBLE_DEVICES=$gpu setsid nohup python grpo_shuffled.py "${COMMON_ARGS[@]}" "$@" \
        --seed "$seed" --out "logs/${name}.json" --delta-dir "$DELTA_ROOT/$name" \
        > "logs/${name}.log" 2>&1 < /dev/null &
    disown
    echo "launched $name on GPU $gpu (pid $!)"
}

launch 0 true_seed0 0
launch 1 true_seed1 1
launch 2 shuffled_seed0 0 --shuffle-rewards
launch 3 shuffled_seed1 1 --shuffle-rewards
