#!/usr/bin/env bash
# Does the subnetwork a bf16 update-mask analysis identifies actually matter for training?
#
# Same GRPO recipe as launch_runs.sh, but updates are restricted to a fixed coordinate
# set. subnet is the set a real RL run made visible; binade is a random set with the same
# count inside every W0 binade; uniform is a random set matched only on size. If subnet
# and binade land in the same place, the published subnetwork carries no training-level
# content beyond its W0 magnitude profile.
#
# true_seed0/true_seed1 from launch_runs.sh are the unrestricted reference.
[ -n "${RL_ENV_SCRIPT:-}" ] && source "$RL_ENV_SCRIPT"
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

DELTA_ROOT="${RL_DELTA_ROOT:-deltas/minicpm5_2b}"
MASK_DIR=$DELTA_ROOT/masks
COMMON_ARGS=(--beta2 0.999 --lr 1e-6 --steps 100 --prompts-per-step 6 --group-size 8
             --max-new-tokens 576 --micro-batch 4 --eval-every 10
             --save-delta-steps 25,50,100)

launch() {
    local gpu=$1 name=$2 seed=$3 mask=$4
    CUDA_VISIBLE_DEVICES=$gpu setsid nohup python grpo_shuffled.py "${COMMON_ARGS[@]}" \
        --seed "$seed" --update-mask "$MASK_DIR/mask_${mask}.safetensors" \
        --out "logs/${name}.json" --delta-dir "$DELTA_ROOT/$name" \
        > "logs/${name}.log" 2>&1 < /dev/null &
    disown
    echo "launched $name on GPU $gpu"
}

launch 0 subnet_mask_seed0 0 subnet
launch 1 binade_mask_seed0 0 binade
launch 2 uniform_mask_seed0 0 uniform
launch 3 subnet_mask_seed1 1 subnet
launch 5 binade_mask_seed1 1 binade
